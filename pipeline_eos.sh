#!/bin/bash
# Evaluation pipeline for the EOS ablation. Mirrors pipeline.sh exactly except paths.
cd /data/xulianming/gpt4rec
PY=/data/soft/anaconda3/envs/py312/bin/python
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=outputs/gpt2_ft_eos/epoch20
mkdir -p results_eos

echo "waiting for EOS training to finish..."
for i in $(seq 1 480); do
  if grep -q WRAPPER_DONE logs/train_eos.log; then break; fi
  if grep -q "^FAILED" logs/train_eos.log; then echo "TRAIN_FAILED"; exit 1; fi
  sleep 60
done
if [ ! -d "$CKPT" ]; then echo "NO_CKPT $CKPT"; exit 1; fi
echo "checkpoint ready: $CKPT"

$PY scripts/02_generate_queries.py --model $CKPT --split val --limit 800 \
  --beams 10 --batch-size 8 --out results_eos/val_m10.json || { echo FAILED_valgen; exit 1; }

$PY scripts/03_bm25_grid.py --queries results_eos/val_m10.json \
  --out results_eos/bm25_grid.json || { echo FAILED_grid; exit 1; }

for m in 5 10 20 40; do
  bs=8; if [ $m -ge 20 ]; then bs=4; fi; if [ $m -ge 40 ]; then bs=1; fi
  $PY scripts/02_generate_queries.py --model $CKPT --split test \
    --beams $m --batch-size $bs --out results_eos/test_m${m}.json || { echo FAILED_testgen_m$m; exit 1; }
done

# primary: re-searched BM25 params (faithful pipeline)
$PY scripts/04_evaluate.py \
  --queries results_eos/test_m5.json results_eos/test_m10.json results_eos/test_m20.json results_eos/test_m40.json \
  --bm25 results_eos/bm25_grid.json --out results_eos/eval_beauty_test.json || { echo FAILED_eval; exit 1; }

$PY scripts/04_evaluate.py \
  --queries results_eos/test_m5.json results_eos/test_m10.json results_eos/test_m20.json results_eos/test_m40.json \
  --bm25 results_eos/bm25_grid.json --cat-level 3 --out results_eos/eval_beauty_test_cat3.json || { echo FAILED_eval3; exit 1; }

# control: same BM25 params as the original run, isolating the training change
$PY scripts/04_evaluate.py \
  --queries results_eos/test_m5.json results_eos/test_m10.json results_eos/test_m20.json results_eos/test_m40.json \
  --bm25 results/bm25_grid.json --out results_eos/eval_fixed_bm25.json || { echo FAILED_evalfixed; exit 1; }

echo PIPELINE_EOS_DONE