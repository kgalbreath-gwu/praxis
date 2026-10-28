#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Experiment 12 - GPT-6 Luna
# Remaining production runs:
#   Domain-Adaptive: Runs 2-3
#   Generic:         Runs 1-3
# ============================================================

# Make conda available inside tmux/non-interactive shells
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

PYTHON_DIR="/home/kevin/repos/praxis/python"
SCRIPT="${PYTHON_DIR}/ontology_corpus_induction_v1_8.py"

EXPERIMENT_NAME="exp12_domain_adaptive_v_generic"

GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

CORPUS_SELECTION="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic/corpus_selection.json"

PROVIDER="openai"
MODEL="gpt-6-luna"

# Frozen Experiment 12 configuration
SAMPLE_SIZE=50
SAMPLE_SEED=42
BATCH_SIZE=10
CLAIMS_TO_USE=2
CHUNKS_TO_USE=2

DISCOVERY_TOKENS=10000
CURATION_TOKENS=40000
REASONING_EFFORT="medium"


run_experiment() {
    local CONDITION="$1"
    local RUN_NUMBER="$2"

    echo
    echo "============================================================"
    echo "Starting GPT-6 Luna"
    echo "Condition: ${CONDITION}"
    echo "Run:       ${RUN_NUMBER}"
    echo "Started:   $(date)"
    echo "============================================================"
    echo

    python "$SCRIPT" \
        --experiment-name "$EXPERIMENT_NAME" \
        --discovery-mode batch \
        --sample-size "$SAMPLE_SIZE" \
        --sample-seed "$SAMPLE_SEED" \
        --batch-size "$BATCH_SIZE" \
        --claims-to-use "$CLAIMS_TO_USE" \
        --chunks-to-use "$CHUNKS_TO_USE" \
        --max-output-tokens-discovery "$DISCOVERY_TOKENS" \
        --max-output-tokens-curation "$CURATION_TOKENS" \
        --prompt-condition "$CONDITION" \
        --provider "$PROVIDER" \
        --model "$MODEL" \
        --reasoning-effort "$REASONING_EFFORT" \
        --gold-dir "$GOLD_DIR" \
        --patent-selection-file "$CORPUS_SELECTION" \
        --notes "Experiment 12 GPT-6 Luna ${CONDITION} production run ${RUN_NUMBER}; frozen 50-patent corpus; reasoning effort medium"

    echo
    echo "============================================================"
    echo "COMPLETED GPT-6 Luna"
    echo "Condition: ${CONDITION}"
    echo "Run:       ${RUN_NUMBER}"
    echo "Finished:  $(date)"
    echo "============================================================"
    echo
}


echo "============================================================"
echo "Experiment 12 - GPT-6 Luna"
echo "Remaining five production runs"
echo
echo "Pipeline:       ontology_corpus_induction_v1_8"
echo "Model:          $MODEL"
echo "Reasoning:      $REASONING_EFFORT"
echo "Corpus:         $CORPUS_SELECTION"
echo "Sample size:    $SAMPLE_SIZE"
echo "Seed:           $SAMPLE_SEED"
echo "Batch size:     $BATCH_SIZE"
echo "Discovery max:  $DISCOVERY_TOKENS"
echo "Curation max:   $CURATION_TOKENS"
echo
echo "Run sequence:"
echo "  1. Domain-Adaptive Run 2"
echo "  2. Domain-Adaptive Run 3"
echo "  3. Generic Run 1"
echo "  4. Generic Run 2"
echo "  5. Generic Run 3"
echo "============================================================"
echo


# ------------------------------------------------------------
# Domain-Adaptive
# Run 1 already completed successfully:
# corpus_run_20261026_201852_gpt-6-luna
# ------------------------------------------------------------

run_experiment "domain_adaptive" 2
run_experiment "domain_adaptive" 3


# ------------------------------------------------------------
# Generic
# ------------------------------------------------------------

run_experiment "generic" 1
run_experiment "generic" 2
run_experiment "generic" 3


echo
echo "============================================================"
echo "ALL REMAINING GPT-6 LUNA RUNS COMPLETED SUCCESSFULLY"
echo "Finished: $(date)"
echo "============================================================"