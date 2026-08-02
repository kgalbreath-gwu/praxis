#!/bin/bash

python /home/kevin/repos/praxis/python/ontology_corpus_induction_v1_1.py \
--experiment-name exp10_model_comparison \
--notes "50-patent run with frozen pipeline, prompt and everything else to compare model output" \
--model gpt-5.5 \
--gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
--patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp10_model_comparison/corpus_selection.json \
--claims-to-use 2 \
--chunks-to-use 2 \
--max-output-tokens-discovery 12000 \
--max-output-tokens-curation 24000