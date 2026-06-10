#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-models/Qwen2.5-0.5B-Instruct}"
mkdir -p "${OUT_DIR}"

files=(
  config.json
  configuration.json
  generation_config.json
  merges.txt
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.json
)

for f in "${files[@]}"; do
  url="https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/${f}"
  out="${OUT_DIR}/${f}"
  if [ -s "${out}" ]; then
    echo "[model] exists: ${out}"
    continue
  fi
  echo "[model] downloading ${f}"
  curl -L --retry 5 --retry-delay 2 -C - -o "${out}" "${url}"
done

if command -v ls >/dev/null 2>&1; then
  ls -lh "${OUT_DIR}"
else
  echo "[model] model directory ready: ${OUT_DIR}"
fi
