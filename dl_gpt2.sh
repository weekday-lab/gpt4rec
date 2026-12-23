#!/bin/bash
D=/data/xulianming/gpt4rec/models/gpt2
mkdir -p $D
B=https://hf-mirror.com/openai-community/gpt2/resolve/main
ok=1
for f in config.json generation_config.json vocab.json merges.txt tokenizer.json tokenizer_config.json model.safetensors; do
  for try in 1 2 3 4 5; do
    curl -L --retry 3 --retry-delay 5 -m 1800 -sS -o "$D/$f.part" "$B/$f" && mv "$D/$f.part" "$D/$f" && break
    echo "retry $f attempt $try"; sleep 10
  done
  if [ ! -s "$D/$f" ]; then echo "MISSING $f"; ok=0; fi
done
ls -la $D
if [ $ok -eq 1 ]; then echo ALLDONE; else echo FAILED; fi
