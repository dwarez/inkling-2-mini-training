#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ADAPTER_REPO:?Set ADAPTER_REPO to a new model repo in your namespace}"
IMAGE=cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18
STEPS=${MAX_STEPS:-104}
BUNDLE=$(tar -czf - sft.sh stack.txt tatqa_sft.py inkling_poc.py inkling-sft.patch gpu_memory.sh eval/prepare_tatqa.py | base64 | tr -d '\n')
hf jobs run --detach --name "inkling-verl-tatqa-sft-$STEPS" --flavor h200x8 --timeout 6h --secrets HF_TOKEN \
    --env "MAX_STEPS=$STEPS" --env "ADAPTER_REPO=$ADAPTER_REPO" "$IMAGE" \
    bash -c "set -e; echo $BUNDLE | base64 -d | tar xz; bash sft.sh"
