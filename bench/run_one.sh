#!/bin/bash
# run_one.sh <tree> <mode> <layout> <scenario> <tm|rss> <num_blocks> <warm> <rep>
T=$1; M=$2; L=$3; S=$4; K=$5; NB=$6; W=$7; REP=$8
R=/mnt/data/bopang/mem01
case $T in base|cand) tree=/mnt/data/bopang/cpu01/$T;; head) tree=$R/head;; head2) tree=$R/head2;; esac
name=${L}_${T}_${M}_${S}_${K}_w${W}_$REP
out=$R/results/main/$name.json
[ -s $out ] && exit 0
tmflag=""; [ $K = tm ] && tmflag=--tm
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=$tree:$R/bench timeout 5400 \
  /home/bopang/vllm/.venv/bin/python $R/bench/mem01_bench.py --tree $tree --mode $M --layout $L \
  --scenario $S $tmflag --num-blocks $NB --warm $W --cycles 60 --out $out > $R/logs/main/$name.log 2>&1
echo "$name exit=$?"
