#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Experiment 12 - GPT-6.1 Sol
# Gold Standard v1.0
#
# Runs:
#   Domain-Adaptive: Run 2, Run 3
#   Generic:         Run 1, Run 2, Run 3
#
# Domain-Adaptive Run 1 is executed separately and validated
# before this script is started.
# ============================================================

PYTHON_SCRIPT="/home/kevin/repos/praxis/python/ontology_corpus_induction_v1_7.py"

GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

CORPUS_SELECTION="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic/corpus_selection.json"

EXPERIMENT_NAME="exp12_domain_adaptive_v_generic"

MODEL="gpt-6.1-sol"
PROVIDER="openai"
REASONING_EFFORT="medium"

SAMPLE_SIZE=50
SAMPLE_SEED=42
BATCH_SIZE=10
CLAIMS_TO_USE=2
CHUNKS_TO_USE=2

MAX_DISCOVERY_TOKENS=10000
MAX_CURATION_TOKENS=40000


# ------------------------------------------------------------
# Sanity checks
# ------------------------------------------------------------

echo "============================================================"
echo "Experiment 12 - GPT-6.1 Sol"
echo "============================================================"
echo "Python script:       ${PYTHON_SCRIPT}"
echo "Gold standard:       ${GOLD_DIR}"
echo "Corpus selection:    ${CORPUS_SELECTION}"
echo "Model:               ${MODEL}"
echo "Reasoning effort:    ${REASONING_EFFORT}"
echo "Sample size:         ${SAMPLE_SIZE}"
echo "Batch size:          ${BATCH_SIZE}"
echo "Discovery tokens:    ${MAX_DISCOVERY_TOKENS}"
echo "Curation tokens:     ${MAX_CURATION_TOKENS}"
echo "============================================================"
echo

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: Python script not found:"
    echo "${PYTHON_SCRIPT}"
    exit 1
fi

if [[ ! -d "${GOLD_DIR}" ]]; then
    echo "ERROR: Gold standard directory not found:"
    echo "${GOLD_DIR}"
    exit 1
fi

if [[ ! -f "${CORPUS_SELECTION}" ]]; then
    echo "ERROR: Frozen corpus selection not found:"
    echo "${CORPUS_SELECTION}"
    exit 1
fi


# ------------------------------------------------------------
# Run function
# ------------------------------------------------------------

run_experiment () {

    CONDITION="$1"
    RUN_NUMBER="$2"

    echo
    echo "============================================================"
    echo "STARTING"
    echo "Model:      ${MODEL}"
    echo "Condition:  ${CONDITION}"
    echo "Run:        ${RUN_NUMBER}"
    echo "Started:    $(date)"
    echo "============================================================"
    echo

    python "${PYTHON_SCRIPT}" \
        --experiment-name "${EXPERIMENT_NAME}" \
        --discovery-mode batch \
        --sample-size "${SAMPLE_SIZE}" \
        --sample-seed "${SAMPLE_SEED}" \
        --batch-size "${BATCH_SIZE}" \
        --claims-to-use "${CLAIMS_TO_USE}" \
        --chunks-to-use "${CHUNKS_TO_USE}" \
        --max-output-tokens-discovery "${MAX_DISCOVERY_TOKENS}" \
        --max-output-tokens-curation "${MAX_CURATION_TOKENS}" \
        --prompt-condition "${CONDITION}" \
        --provider "${PROVIDER}" \
        --model "${MODEL}" \
        --reasoning-effort "${REASONING_EFFORT}" \
        --gold-dir "${GOLD_DIR}" \
        --patent-selection-file "${CORPUS_SELECTION}" \
        --notes "Experiment 12 - 50 patents - run ${RUN_NUMBER} - ${CONDITION} - GS v1.0"

    echo
    echo "============================================================"
    echo "COMPLETED"
    echo "Model:      ${MODEL}"
    echo "Condition:  ${CONDITION}"
    echo "Run:        ${RUN_NUMBER}"
    echo "Finished:   $(date)"
    echo "============================================================"
    echo
}


# ============================================================
# DOMAIN-ADAPTIVE
# Run 1 was executed separately.
# ============================================================

run_experiment "domain_adaptive" 2
run_experiment "domain_adaptive" 3


# ============================================================
# GENERIC
# ============================================================

run_experiment "generic" 1
run_experiment "generic" 2
run_experiment "generic" 3


# ============================================================
# Complete
# ============================================================

echo
echo "============================================================"
echo "GPT-6.1 SOL EXPERIMENT 12 RUNS COMPLETE"
echo "Completed: $(date)"
echo "============================================================"