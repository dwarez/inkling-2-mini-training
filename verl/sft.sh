#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VERL=ed5c92658fe1b815b7146edbcebf6eb09319cba9
STEPS=${MAX_STEPS:-104}
mkdir verl-src
curl -fsSL "https://codeload.github.com/verl-project/verl/tar.gz/$VERL" | tar -xz -C verl-src --strip-components=1
dnf -qy install patch
patch -d verl-src -p1 < inkling-sft.patch
cp inkling_poc.py verl-src/verl/
uv pip install --python /opt/venv/bin/python --override stack.txt --extra-index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://wheels.vllm.ai/f07ca06331e194be6b7ef56504f38a0f258535ee --index-strategy unsafe-best-match ./verl-src
MODEL=$(hf download thinkingmachines/Inkling-2-Mini --quiet --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
python eval/prepare_tatqa.py
TARGETS='.*language_model.*\.self_attn\.(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear|o_proj\.gate_proj|sink_proj|relative_position_bias\.linear)'
LAYERS='[Inkling2LoopSlidingDecoderLayer,Inkling2LoopFullDecoderLayer,Inkling2LoopSlidingLoopDecoderLayer,Inkling2LoopFullLoopDecoderLayer,Inkling2VisionEncoderLayer]'
args=(
    model.path="$MODEL" +model.override_config.attn_implementation=eager
    model.enable_gradient_checkpointing=True model.lora_rank=16 model.lora_alpha=32
    "model.target_modules='$TARGETS'"
    engine.strategy=fsdp2 engine.model_dtype=bf16 engine.fsdp_size=8
    "+engine.wrap_policy.transformer_layer_cls_to_wrap=$LAYERS"
    data.train_files="$PWD/data/tatqa/train.parquet" data.custom_cls.path="$PWD/tatqa_sft.py"
    data.custom_cls.name=TATQASFTDataset data.train_batch_size=128 data.micro_batch_size_per_gpu=1
    data.use_dynamic_bsz=False data.max_length=8192 data.num_workers=2
    optim.lr=1e-4 optim.lr_scheduler_type=cosine optim.lr_warmup_steps=10
    trainer.seed=42 trainer.total_epochs=1 trainer.total_training_steps="$STEPS"
    trainer.n_gpus_per_node=8 trainer.resume_mode=disable trainer.balance_batch=False
    'trainer.logger=[console]' trainer.default_local_dir="$PWD/sft-checkpoints"
)
python -m verl.trainer.sft_trainer --cfg job "${args[@]}"
./gpu_memory.sh start train
torchrun --standalone --nproc_per_node=8 -m verl.trainer.sft_trainer "${args[@]}"
./gpu_memory.sh stop train
adapter="sft-checkpoints/global_step_${STEPS}/lora_adapter"
test -s "$adapter/adapter_model.safetensors"
if [[ -n ${ADAPTER_REPO:-} ]]; then hf upload "$ADAPTER_REPO" "$adapter" . --private; fi
