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

"$PYTHON" -u /home/kevin/repos/praxis/python/ontology_corpus_induction_v1_4.py \
  --experiment-name exp10_model_comparison \
  --notes "50-patent frozen-protocol model comparison replicate using Qwen3-32B" \
  --provider local_vllm \
  --model qwen3-32b \
  --local-vllm-base-url http://localhost:8000/v1 \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp10_model_comparison/corpus_selection.json \
  --sample-size 50 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 48000 \
  --max-output-tokens-curation 64000