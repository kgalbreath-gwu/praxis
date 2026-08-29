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
  /home/kevin/repos/praxis/python/ontology_corpus_induction_v1_5.py \
  --experiment-name exp10_mistral_one_patent \
  --notes "Mistral Small 3.1 24B local one-patent smoke test" \
  --provider local_vllm \
  --model mistral-small-31-24b \
  --local-vllm-base-url http://localhost:8000/v1 \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --sample-size 1 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 12000 \
  --max-output-tokens-curation 24000 \
  --discovery-mode document \
  --subontology-size 10