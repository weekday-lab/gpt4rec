#!/bin/bash
# Resume: m=40 generation at batch 1 (avoids beam-search logits OOM), then evaluation.
cd /data/xulianming/gpt4rec
PY=/data/soft/anaconda3/envs/py312/bin/python
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=outputs/gpt2_ft/epoch20

for f in results/test_m5.json results/test_m10.json results/test_m20.json results/bm25_grid.json; do
  if [ ! -s "$f" ]; then echo "MISSING $f"; exit 1; fi
done
if [ ! -d "$CKPT" ]; then echo "NO_CKPT $CKPT"; exit 1; fi

$PY scripts/02_generate_queries.py --model $CKPT --split test \
  --beams 40 --batch-size 1 --out results/test_m40.json || { echo FAILED_testgen_m40; exit 1; }

$PY scripts/04_evaluate.py \
  --queries results/test_m5.json results/test_m10.json results/test_m20.json results/test_m40.json \
  --bm25 results/bm25_grid.json --out results/eval_beauty_test.json || { echo FAILED_eval; exit 1; }

echo RESUME_DONE