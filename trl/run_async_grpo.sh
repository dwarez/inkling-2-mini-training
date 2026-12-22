#!/bin/bash
# AsyncGRPO GSM8K on one HF Jobs node with 8 GPUs, then the GSM8K test accuracy and serving latency of the adapter.
# Training: vLLM on GPUs 0-3 (tensor parallel; AsyncGRPO syncs LoRA adapters only to a server without data
# parallelism), trainer (FSDP2) on GPUs 4-7. Eval: vLLM data parallel on all 8 GPUs.
# Logs the peak GPU memory of training and of inference, and uploads the adapter to a private Hub repo.
set -e
cd "$(dirname "$0")"
IMAGE=${IMAGE:-cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18}
MODEL_REVISION=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
ADAPTER_REPO=${ADAPTER_REPO:-hf-dwarez/inkling-2-mini-gsm8k-grpo-lora}
BUNDLE=$(tar cz grpo_gsm8k_async.py inkling_lora.py fsdp2.yaml evaluate.py bench_serving.sh gpu_memory.sh \
    | base64 | tr -d '\n')
read -r -d '' JOB <<EOF || true
set -e
echo $BUNDLE | base64 -d | tar xz
export MODEL_REVISION=$MODEL_REVISION
CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve thinkingmachines/Inkling-2-Mini \
    --revision $MODEL_REVISION --tokenizer-revision $MODEL_REVISION \
    --tensor-parallel-size 4 --gpu-memory-utilization 0.9 --max-model-len 8192 --limit-mm-per-prompt '{"image": 0}' \
    --logprobs-mode processed_logprobs --enable-lora --max-lora-rank 16 --max-loras 6 > vllm.log 2>&1 &
VLLM_PID=\$!
for i in \$(seq 480); do curl -sf localhost:8000/health > /dev/null && break; kill -0 \$VLLM_PID || break; sleep 5; done
curl -sf localhost:8000/health > /dev/null || { echo "=== vLLM did not start"; grep -nE "Error|error:" vllm.log | grep -v "core.py" | head -40; tail -40 vllm.log; exit 1; }
echo "=== vLLM ready"
./gpu_memory.sh start train
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --config_file fsdp2.yaml \
    --num_processes 4 grpo_gsm8k_async.py --max_steps ${MAX_STEPS:-10} || { grep -nE "Error|error:" vllm.log | grep -v "core.py" | head -40; tail -40 vllm.log; exit 1; }
./gpu_memory.sh stop train
echo "=== GRPO done"
kill \$VLLM_PID; wait \$VLLM_PID || true
hf upload $ADAPTER_REPO inkling-gsm8k-grpo/adapter . --private
# vLLM's tokenizer threads default to one per CPU in each API server process, past the container's thread limit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=8 vllm serve thinkingmachines/Inkling-2-Mini --revision $MODEL_REVISION --tokenizer-revision $MODEL_REVISION --data-parallel-size 8 --max-model-len 131072 \
    --gpu-memory-utilization 0.9 --limit-mm-per-prompt '{"image": 0}' --reasoning-parser inkling \
    --enable-lora --max-lora-rank 16 --lora-modules gsm8k-grpo=inkling-gsm8k-grpo/adapter > vllm-eval.log 2>&1 &
for i in \$(seq 480); do curl -sf localhost:8000/health > /dev/null && break; pgrep -f "vllm serve" > /dev/null || break; sleep 5; done
curl -sf localhost:8000/health > /dev/null || { echo "=== vLLM did not start"; grep -nE "Error|error:" vllm-eval.log | grep -v "core.py" | head -40; tail -40 vllm-eval.log; exit 1; }
echo "=== vLLM eval ready"
./gpu_memory.sh start inference
python evaluate.py gsm8k --split test --model gsm8k-grpo --output gsm8k-test.json --emit-artifact
./bench_serving.sh gsm8k-grpo gsm8k
./gpu_memory.sh stop inference
EOF
hf jobs run --detach --flavor "${FLAVOR:-h200x8}" --timeout ${TIMEOUT:-6h} --secrets HF_TOKEN "$IMAGE" bash -c "$JOB"
