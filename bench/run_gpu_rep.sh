#!/bin/bash
# Back-to-back repeat of GPU probes on one GPU: run_gpu_rep.sh <gpu> <name> <model> <mml> <arm...> (arm = tree:mode:tag)
G=$1; NAME=$2; MODEL=$3; MML=$4; shift 4
R=/mnt/data/bopang/mem01; PY=${PY:-/home/bopang/vllm/.venv/bin/python}; TROOT=${TROOT:-/mnt/data/bopang/cpu01}
for arm in "$@"; do
  IFS=: read t m tag <<< "$arm"
  tree=$TROOT/$t
  CUDA_VISIBLE_DEVICES=$G VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONPATH=$tree timeout 1800 $PY $R/bench/gpu_probe.py \
    --tree $tree --mode $m --model $MODEL --tp 1 --max-model-len $MML --out $R/results/gpu/${NAME}_${t}_${m}_$tag.json \
    > $R/logs/gpu_${NAME}_${t}_${m}_$tag.log 2>&1
  echo "$NAME $t $m $tag exit=$?"
done
