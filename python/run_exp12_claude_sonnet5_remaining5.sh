#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Experiment 12 - Claude Sonnet 5
#
# Remaining production runs (DA Run 1 already completed):
#   Domain-Adaptive: Runs 2-3
#   Generic:         Runs 1-3
#
# Frozen Experiment 12 corpus/configuration.
# ============================================================

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

PYTHON_DIR="/home/kevin/repos/praxis/python"
SCRIPT="${PYTHON_DIR}/ontology_corpus_induction_v1_10.py"

EXPERIMENT_NAME="exp12_domain_adaptive_v_generic"

GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

CORPUS_SELECTION="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic/corpus_selection.json"

PROVIDER="anthropic"
MODEL="claude-sonnet-5"


# ------------------------------------------------------------
# Frozen Experiment 12 configuration
# ------------------------------------------------------------

SAMPLE_SIZE=50
SAMPLE_SEED=42
BATCH_SIZE=10

CLAIMS_TO_USE=2
CHUNKS_TO_USE=2

DISCOVERY_TOKENS=20000
CURATION_TOKENS=20000
CURATION_RELATION_PARTITION_SIZE=250


# ------------------------------------------------------------
# Run function
# ------------------------------------------------------------

run_experiment() {

    local CONDITION="$1"
    local RUN_NUMBER="$2"

    echo
    echo "============================================================"
    echo "Starting Experiment 12 - Claude Sonnet 5"
    echo
    echo "Condition: ${CONDITION}"
    echo "Run:       ${RUN_NUMBER}"
    echo "Started:   $(date)"
    echo "============================================================"
    echo

    python -u "$SCRIPT" \
        --experiment-name "$EXPERIMENT_NAME" \
        --discovery-mode batch \
        --sample-size "$SAMPLE_SIZE" \
        --sample-seed "$SAMPLE_SEED" \
        --batch-size "$BATCH_SIZE" \
        --claims-to-use "$CLAIMS_TO_USE" \
        --chunks-to-use "$CHUNKS_TO_USE" \
        --max-output-tokens-discovery "$DISCOVERY_TOKENS" \
        --max-output-tokens-curation "$CURATION_TOKENS" \
        --curation-relation-partition-size "$CURATION_RELATION_PARTITION_SIZE" \
        --prompt-condition "$CONDITION" \
        --provider "$PROVIDER" \
        --model "$MODEL" \
        --gold-dir "$GOLD_DIR" \
        --patent-selection-file "$CORPUS_SELECTION" \
        --notes "Experiment 12 Claude Sonnet 5 ${CONDITION} production run ${RUN_NUMBER}; frozen 50-patent corpus"

    echo
    echo "============================================================"
    echo "COMPLETED Claude Sonnet 5"
    echo
    echo "Condition: ${CONDITION}"
    echo "Run:       ${RUN_NUMBER}"
    echo "Finished:  $(date)"
    echo "============================================================"
    echo
}


# ------------------------------------------------------------
# Experiment header
# ------------------------------------------------------------

echo
echo "============================================================"
echo "EXPERIMENT 12 - CLAUDE SONNET 5"
echo "============================================================"
echo
echo "Pipeline:       ontology_corpus_induction_v1_10"
echo "Provider:       $PROVIDER"
echo "Model:          $MODEL"
echo
echo "Corpus:"
echo "  $CORPUS_SELECTION"
echo
echo "Gold standard:"
echo "  $GOLD_DIR"
echo
echo "Sample size:    $SAMPLE_SIZE"
echo "Seed:           $SAMPLE_SEED"
echo "Batch size:     $BATCH_SIZE"
echo "Claims/use:     $CLAIMS_TO_USE"
echo "Chunks/use:     $CHUNKS_TO_USE"
echo "Discovery max:  $DISCOVERY_TOKENS"
echo "Curation max:   $CURATION_TOKENS"
echo "Relation part.: $CURATION_RELATION_PARTITION_SIZE"
echo
echo "Run sequence:"
echo "  1. Domain-Adaptive Run 2"
echo "  2. Domain-Adaptive Run 3"
echo "  3. Generic Run 1"
echo "  4. Generic Run 2"
echo "  5. Generic Run 3"
echo
echo "============================================================"
echo


# ============================================================
# DOMAIN-ADAPTIVE RUNS
# ============================================================

run_experiment "domain_adaptive" 2
run_experiment "domain_adaptive" 3


# ============================================================
# GENERIC RUNS
# ============================================================

run_experiment "generic" 1
run_experiment "generic" 2
run_experiment "generic" 3


# ============================================================
# Complete
# ============================================================

echo
echo "============================================================"
echo "REMAINING CLAUDE SONNET 5 EXPERIMENT 12 RUNS COMPLETED"
echo
echo "Completed by this script: 5"
echo "  Domain-Adaptive: 2 (Runs 2-3)"
echo "  Generic:         3 (Runs 1-3)"
echo "  DA Run 1:        previously completed"
echo
echo "Finished: $(date)"
echo "============================================================"