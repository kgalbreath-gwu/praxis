#!/usr/bin/env bash

set -euo pipefail

python /home/kevin/repos/praxis/python/ontology_corpus_induction_v1_3.py \
  --experiment-name exp10_model_comparison \
  --notes "50-patent frozen-protocol model comparison replicate using Gemini" \
  --provider google \
  --model gemini-3.1-pro-preview \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp10_model_comparison/corpus_selection.json \
  --sample-size 50 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 12000 \
  --max-output-tokens-curation 24000