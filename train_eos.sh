#!/bin/bash
# Single-variable ablation: identical hyperparameters to train.sh, plus EOS at the end
# of each training text. Writes to a separate directory so the original run is preserved.
cd /data/xulianming/gpt4rec
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/data/soft/anaconda3/envs/py312/bin/python scripts/01_train_gpt2.py \
  --epochs 20 --batch-size 8 --grad-accum 2 --lr 1e-4 --weight-decay 0.01 --warmup 2000 \
  --max-len 512 --save-every 2 --log-every 100 --amp fp16 --append-eos \
  --out-dir outputs/gpt2_ft_eos
rc=$?
if [ $rc -ne 0 ]; then echo "FAILED rc=$rc"; else echo "WRAPPER_DONE"; fi