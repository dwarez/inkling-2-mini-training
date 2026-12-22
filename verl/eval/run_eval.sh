#!/bin/bash
# Held-out eval on HF Jobs: vLLM (128k context, data parallel on every GPU) serves the base model, or a LoRA adapter
# from the Hub on it; TAT-QA and/or GSM8K accuracy, serving latency on the same prompts and the peak GPU memory.
#   TASKS="tatqa gsm8k"  tasks to run (default both)
#   ADAPTER_REPO=...     Hub repo of a LoRA adapter to evaluate instead of the base model
#   TATQA_MAX_TOKENS=256 output limit for TAT-QA
#   BENCH=1              run the latency benchmark (set to 0 to skip)
set -e
cd "$(dirname "$0")"
IMAGE=${IMAGE:-cr.hf.co/hf-dwarez/inkling-2-mini-trl@sha256:af06fbb250af30ac1674316192d32ffc1584fcc6aac648f4a7435630e9ea2f18}
MODEL_REVISION=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
NUM_GPUS=${NUM_GPUS:-8}
TASKS=${TASKS:-tatqa gsm8k}
TATQA_COMMIT=870accc41953dcde885aabeb963d94aabdc0fbc3
if [ -n "${ADAPTER_REPO:-}" ]; then
    : "${ADAPTER_REVISION:?Set ADAPTER_REVISION to the adapter commit SHA}"
    SERVED=adapter
    LORA_ARGS="--enable-lora --max-lora-rank 16 --lora-modules adapter=adapter"
else
    SERVED=thinkingmachines/Inkling-2-Mini
    LORA_ARGS=""
fi
STEPS=""
for TASK in $TASKS; do
    if [ "$TASK" = tatqa ]; then
        for SPLIT in validation test; do
            for BUDGET in ${TATQA_BUDGETS:-${TATQA_MAX_TOKENS:-256 4096}}; do
                STEPS+="python evaluate.py tatqa --split $SPLIT --model $SERVED --max_tokens $BUDGET --output tatqa-$SPLIT-$BUDGET.json --emit-artifact"$'\n'
            done
        done
    else
        STEPS+="python evaluate.py gsm8k --split test --model $SERVED --output gsm8k-test.json --emit-artifact"$'\n'
    fi
    [ "${BENCH:-1}" = 0 ] || STEPS+="./bench_serving.sh $SERVED $TASK"$'\n'
done
BUNDLE=$(tar cz evaluate.py grpo_gsm8k_async.py inkling_lora.py prepare_tatqa.py bench_serving.sh gpu_memory.sh \
    | base64 | tr -d '\n')
read -r -d '' JOB <<EOF || true
set -e
echo $BUNDLE | base64 -d | tar xz
python prepare_tatqa.py --output_dir data/tatqa > /dev/null
mkdir -p tatqa_eval && for f in tatqa_metric.py tatqa_utils.py; do
    curl -fsSL https://raw.githubusercontent.com/NExTplusplus/TAT-QA/$TATQA_COMMIT/\$f -o tatqa_eval/\$f; done
[ -z "${ADAPTER_REPO:-}" ] || hf download ${ADAPTER_REPO:-} --revision ${ADAPTER_REVISION:-} --local-dir adapter > /dev/null
export MODEL_REVISION=$MODEL_REVISION
# vLLM's tokenizer threads default to one per CPU in each API server process, past the container's thread limit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=8 vllm serve thinkingmachines/Inkling-2-Mini --revision $MODEL_REVISION --tokenizer-revision $MODEL_REVISION --data-parallel-size $NUM_GPUS --max-model-len 131072 \
    --gpu-memory-utilization 0.9 --limit-mm-per-prompt '{"image": 0}' --reasoning-parser inkling $LORA_ARGS > vllm.log 2>&1 &
for i in \$(seq 480); do curl -sf localhost:8000/health > /dev/null && break; pgrep -f "vllm serve" > /dev/null || break; sleep 5; done
curl -sf localhost:8000/health > /dev/null || { echo "=== vLLM did not start"; grep -nE "Error|error:" vllm.log | grep -v "core.py" | head -40; tail -40 vllm.log; exit 1; }
echo "=== vLLM ready"
./gpu_memory.sh start inference
$STEPS
./gpu_memory.sh stop inference
EOF
hf jobs run --detach --flavor "${FLAVOR:-h200x8}" --timeout 3h --secrets HF_TOKEN "$IMAGE" bash -c "$JOB"
