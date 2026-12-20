#!/bin/bash
# Usage: run_gpu.sh <gpus> <tp> <name> <model> <max_model_len> <extra_json>
G=$1; TP=$2; NAME=$3; MODEL=$4; MML=$5; EXTRA=${6:-{\}}
R=/mnt/data/bopang/mem01
PY=/home/bopang/vllm/.venv/bin/python
for arm in "base native" "cand block" "cand auto"; do
  set -- $arm
  tree=/mnt/data/bopang/cpu01/$1
  CUDA_VISIBLE_DEVICES=$G VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DEEP_GEMM_WARMUP=skip PYTHONPATH=$tree \
    timeout 1800 $PY $R/bench/gpu_probe.py --tree $tree --mode $2 --model $MODEL --tp $TP \
    --max-model-len $MML --extra "$EXTRA" --out $R/results/gpu/${NAME}_$1_$2.json \
    > $R/logs/gpu_${NAME}_$1_$2.log 2>&1
  echo "$NAME $1 $2 exit=$?"
done
