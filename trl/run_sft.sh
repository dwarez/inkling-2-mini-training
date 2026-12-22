#!/bin/bash
# TAT-QA SFT on one HF Jobs node (FSDP2 on every GPU), then the held-out eval and the serving latency of the adapter.
# Logs the peak GPU memory of training and of inference, and uploads the adapter to a private Hub repo.
set -e
cd "$(dirname "$0")"
IMAGE=${IMAGE:-cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18}
MODEL_REVISION=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
NUM_GPUS=${NUM_GPUS:-8}
ADAPTER_REPO=${ADAPTER_REPO:-hf-dwarez/inkling-2-mini-tatqa-sft-lora}
TATQA_COMMIT=870accc41953dcde885aabeb963d94aabdc0fbc3
BUNDLE=$(tar cz sft_tatqa.py inkling_lora.py fsdp2.yaml evaluate.py grpo_gsm8k_async.py prepare_tatqa.py \
    bench_serving.sh gpu_memory.sh | base64 | tr -d '\n')
read -r -d '' JOB <<EOF || true
set -e
echo $BUNDLE | base64 -d | tar xz
python prepare_tatqa.py --output_dir data/tatqa > /dev/null
mkdir -p tatqa_eval && for f in tatqa_metric.py tatqa_utils.py; do
    curl -fsSL https://raw.githubusercontent.com/NExTplusplus/TAT-QA/$TATQA_COMMIT/\$f -o tatqa_eval/\$f; done
./gpu_memory.sh start train
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --config_file fsdp2.yaml --num_processes $NUM_GPUS \
    sft_tatqa.py --max_steps ${MAX_STEPS:--1}
./gpu_memory.sh stop train
echo "=== SFT done"
hf upload $ADAPTER_REPO inkling-tatqa-sft/adapter . --private
# vLLM's tokenizer threads default to one per CPU in each API server process, past the container's thread limit
export MODEL_REVISION=$MODEL_REVISION
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=8 vllm serve thinkingmachines/Inkling-2-Mini --revision $MODEL_REVISION --tokenizer-revision $MODEL_REVISION --data-parallel-size $NUM_GPUS --max-model-len 131072 \
    --gpu-memory-utilization 0.9 --limit-mm-per-prompt '{"image": 0}' --reasoning-parser inkling \
    --enable-lora --max-lora-rank 16 --lora-modules tatqa-sft=inkling-tatqa-sft/adapter > vllm.log 2>&1 &
for i in \$(seq 480); do curl -sf localhost:8000/health > /dev/null && break; pgrep -f "vllm serve" > /dev/null || break; sleep 5; done
curl -sf localhost:8000/health > /dev/null || { echo "=== vLLM did not start"; grep -nE "Error|error:" vllm.log | grep -v "core.py" | head -40; tail -40 vllm.log; exit 1; }
echo "=== vLLM ready"
./gpu_memory.sh start inference
for split in validation test; do
    for budget in 256 4096; do
        python evaluate.py tatqa --split "\$split" --model tatqa-sft --max_tokens "\$budget" \
            --output "tatqa-\$split-\$budget.json" --emit-artifact
    done
done
./bench_serving.sh tatqa-sft tatqa
./gpu_memory.sh stop inference
EOF
hf jobs run --detach --flavor "${FLAVOR:-h200x8}" --timeout 6h --secrets HF_TOKEN "$IMAGE" bash -c "$JOB"
