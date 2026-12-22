#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
: "${ADAPTER_REPO:?Set ADAPTER_REPO to a new model repo in your namespace}"
IMAGE=${IMAGE:-cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18}
NUM_GPUS=${NUM_GPUS:-8}
BUNDLE=$(tar cz sft_tatqa.py prepare_tatqa.py inkling_lora.py fsdp2.yaml gpu_memory.sh | base64 | tr -d '\n')
read -r -d '' JOB <<EOF || true
set -e
echo $BUNDLE | base64 -d | tar xz
python prepare_tatqa.py --output_dir data/tatqa > /dev/null
./gpu_memory.sh start train
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --config_file fsdp2.yaml --num_processes $NUM_GPUS \
    sft_tatqa.py --max_steps ${MAX_STEPS:--1}
./gpu_memory.sh stop train
echo "=== SFT done"
hf upload $ADAPTER_REPO inkling-tatqa-sft/adapter . --private
EOF
hf jobs run --detach --flavor "${FLAVOR:-h200x8}" --timeout 6h --secrets HF_TOKEN "$IMAGE" bash -c "$JOB"
