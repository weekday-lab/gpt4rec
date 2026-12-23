#!/bin/bash
# Wait for fine-tuning, then run the full GPT4Rec evaluation pipeline.
cd /data/xulianming/gpt4rec
PY=/data/soft/anaconda3/envs/py312/bin/python
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=outputs/gpt2_ft/epoch20

echo "waiting for training to finish..."
for i in $(seq 1 480); do
  if grep -q WRAPPER_DONE logs/train.log; then break; fi
  if grep -q "^FAILED" logs/train.log; then echo "TRAIN_FAILED"; exit 1; fi
  sleep 60
done
if [ ! -d "$CKPT" ]; then echo "NO_CKPT $CKPT"; exit 1; fi
echo "checkpoint ready: $CKPT"

$PY scripts/02_generate_queries.py --model $CKPT --split val --limit 800 \
  --beams 10 --batch-size 8 --out results/val_m10.json || { echo FAILED_valgen; exit 1; }

$PY scripts/03_bm25_grid.py --queries results/val_m10.json \
  --out results/bm25_grid.json || { echo FAILED_grid; exit 1; }

for m in 5 10 20 40; do
  bs=8; if [ $m -ge 20 ]; then bs=4; fi; if [ $m -ge 40 ]; then bs=1; fi
  $PY scripts/02_generate_queries.py --model $CKPT --split test \
    --beams $m --batch-size $bs --out results/test_m${m}.json || { echo FAILED_testgen_m$m; exit 1; }
done

$PY scripts/04_evaluate.py \
  --queries results/test_m5.json results/test_m10.json results/test_m20.json results/test_m40.json \
  --bm25 results/bm25_grid.json --out results/eval_beauty_test.json || { echo FAILED_eval; exit 1; }

echo PIPELINE_DONE