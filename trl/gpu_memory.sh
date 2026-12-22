#!/bin/bash
# Samples the memory used on every GPU once a second. Usage: gpu_memory.sh start <phase> | gpu_memory.sh stop <phase>
# `stop` prints the highest memory observed on any GPU during the phase.
set -e
case $1 in
    start)
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 1 > "gpu-memory-$2.csv" &
        echo $! > "gpu-memory-$2.pid"
        ;;
    stop)
        kill "$(cat "gpu-memory-$2.pid")"
        python -c "
import json
peak = {}
for line in open('gpu-memory-$2.csv'):
    gpu, used = (int(x) for x in line.split(','))
    peak[gpu] = max(peak.get(gpu, 0), used)
print(json.dumps({'phase': '$2', 'peak_gpu_memory_mib': max(peak.values()), 'per_gpu_mib': peak}))"
        ;;
esac
