#!/bin/bash
# Latency of a model served by the running vLLM server on held-out prompts: TTFT and ITL p50/p95 at increasing request
# concurrency, with a fixed output length. Usage: bench_serving.sh <served model name> <tatqa|gsm8k>
set -e
MODEL=$1
TASK=$2
python - "$TASK" <<'EOF'
import json
import sys

from datasets import load_dataset

if sys.argv[1] == "tatqa":
    prompts = [p[0]["content"] for p in load_dataset("parquet", data_files="data/tatqa/test.parquet", split="train")["prompt"]]
else:
    from grpo_gsm8k_async import load_gsm8k

    prompts = [p[0]["content"] for p in load_gsm8k("test")["prompt"]]
with open("bench_prompts.jsonl", "w") as f:
    for prompt in prompts:
        f.write(json.dumps({"prompt": prompt}) + "\n")
EOF
EFFORT=$([ "$TASK" = tatqa ] && echo none || echo low)
TOKENIZER=$(hf download thinkingmachines/Inkling-2-Mini --quiet --revision "$MODEL_REVISION" \
    --include 'tokenizer*' --include 'special_tokens_map.json' --include 'chat_template.jinja' \
    --include 'config.json' --include 'tiktoken/*')
for CONCURRENCY in 1 8 32 128; do
    RESULT="bench-${MODEL//\//-}-$TASK-c$CONCURRENCY.json"
    vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --model "$MODEL" \
        --tokenizer "$TOKENIZER" --dataset-name custom --dataset-path bench_prompts.jsonl \
        --num-prompts $((CONCURRENCY * 8 > 64 ? CONCURRENCY * 8 : 64)) --max-concurrency $CONCURRENCY \
        --custom-output-len 256 --ignore-eos --temperature 0 \
        --extra-body "{\"chat_template_kwargs\": {\"reasoning_effort\": \"$EFFORT\"}}" \
        --percentile-metrics ttft,itl,tpot,e2el --metric-percentiles 50,95 \
        --save-result --result-filename "$RESULT" > "${RESULT%.json}.log" 2>&1 || { tail -40 "${RESULT%.json}.log"; exit 1; }
    python -c "
import json
r = json.load(open('$RESULT'))
keys = ['p50_ttft_ms', 'p95_ttft_ms', 'p50_itl_ms', 'p95_itl_ms', 'output_throughput', 'request_throughput']
print(json.dumps({'bench': '$MODEL', 'task': '$TASK', 'concurrency': $CONCURRENCY, **{k: round(r[k], 2) for k in keys}}))"
done
