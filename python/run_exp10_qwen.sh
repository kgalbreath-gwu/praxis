#!/usr/bin/env bash

set -euo pipefail

PYTHON="/home/kevin/miniconda3/envs/praxis_env/bin/python3"

echo "============================================="
echo "Started: $(date)"
echo "Host:    $(hostname)"
echo "Env:     praxis_env"
echo "Python:  $PYTHON"
echo "Version: $($PYTHON --version 2>&1)"
echo "============================================="
echo

"$PYTHON" -u \
  /home/kevin/repos/praxis/python/ontology_corpus_induction_v1_4.py \
  --experiment-name exp10_qwen_moe_one_patent \
  --notes "Qwen3-30B-A3B-Instruct-2507-FP8 local one-patent timing test" \
  --provider local_vllm \
  --model qwen3-30b-a3b-fp8 \
  --local-vllm-base-url http://localhost:8000/v1 \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --sample-size 10 \
  --sample-seed 42 \
  --batch-size 5 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 24000 \
  --max-output-tokens-curation 48000