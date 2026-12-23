#!/bin/bash
cd /data/xulianming/gpt4rec
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/data/soft/anaconda3/envs/py312/bin/python scripts/01_train_gpt2.py \
  --epochs 20 --batch-size 8 --grad-accum 2 --lr 1e-4 --weight-decay 0.01 --warmup 2000 \
  --max-len 512 --save-every 2 --log-every 100 --amp fp16 \
  --out-dir outputs/gpt2_ft
rc=$?
if [ $rc -ne 0 ]; then echo "FAILED rc=$rc"; else echo "WRAPPER_DONE"; fi
