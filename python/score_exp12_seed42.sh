#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Experiment 12 - Score all completed runs under seed42
#
# For every corpus_run_* directory:
#   1. score_ontology_output_v3.py
#   2. evaluate_hallucination_v2_0.py
#
# Outputs:
#   <run>/scoring/
#   <run>/hallucination_scoring_v2_0/
# ============================================================

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

PYTHON_DIR="/home/kevin/repos/praxis/python"

EXPERIMENT_ROOT="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic/seed42"

GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

SCORER="${PYTHON_DIR}/score_ontology_output_v3.py"
HALLUCINATION_EVAL="${PYTHON_DIR}/evaluate_hallucination_v2_0.py"


echo "============================================================"
echo "Experiment 12 - Batch Scoring"
echo "Started: $(date)"
echo
echo "Experiment root:"
echo "  $EXPERIMENT_ROOT"
echo
echo "Gold standard:"
echo "  $GOLD_DIR"
echo "============================================================"
echo


# ------------------------------------------------------------
# Validate required files/directories
# ------------------------------------------------------------

if [[ ! -d "$EXPERIMENT_ROOT" ]]; then
    echo "ERROR: Experiment root does not exist:"
    echo "  $EXPERIMENT_ROOT"
    exit 1
fi

if [[ ! -d "$GOLD_DIR" ]]; then
    echo "ERROR: Gold-standard directory does not exist:"
    echo "  $GOLD_DIR"
    exit 1
fi

if [[ ! -f "$SCORER" ]]; then
    echo "ERROR: Scorer not found:"
    echo "  $SCORER"
    exit 1
fi

if [[ ! -f "$HALLUCINATION_EVAL" ]]; then
    echo "ERROR: Hallucination evaluator not found:"
    echo "  $HALLUCINATION_EVAL"
    exit 1
fi


# ------------------------------------------------------------
# Find run directories
# ------------------------------------------------------------

mapfile -t RUN_DIRS < <(
    find "$EXPERIMENT_ROOT" \
        -mindepth 1 \
        -maxdepth 1 \
        -type d \
        -name 'corpus_run_*' \
        | sort
)

RUN_COUNT="${#RUN_DIRS[@]}"

if [[ "$RUN_COUNT" -eq 0 ]]; then
    echo "ERROR: No corpus_run_* directories found."
    exit 1
fi

echo "Found $RUN_COUNT experiment run(s)."
echo


# ------------------------------------------------------------
# Process each run
# ------------------------------------------------------------

CURRENT=0

for RUN_DIR in "${RUN_DIRS[@]}"; do

    CURRENT=$((CURRENT + 1))

    RUN_NAME="$(basename "$RUN_DIR")"
    ONTOLOGY_OUTPUT="${RUN_DIR}/final_ontology/ontology_output.json"
    SCORING_DIR="${RUN_DIR}/scoring"

    echo
    echo "============================================================"
    echo "[$CURRENT/$RUN_COUNT] $RUN_NAME"
    echo "============================================================"


    # --------------------------------------------------------
    # Verify completed ontology exists
    # --------------------------------------------------------

    if [[ ! -f "$ONTOLOGY_OUTPUT" ]]; then
        echo "WARNING: No final ontology found:"
        echo "  $ONTOLOGY_OUTPUT"
        echo
        echo "Skipping this run."
        continue
    fi


    # --------------------------------------------------------
    # RQ1 / RQ2 scoring
    # --------------------------------------------------------

    echo
    echo "------------------------------------------------------------"
    echo "Running scorer v3"
    echo "------------------------------------------------------------"

    python "$SCORER" \
        --gold-dir "$GOLD_DIR" \
        --llm-output "$ONTOLOGY_OUTPUT" \
        --out-dir "$SCORING_DIR" \
        --ontology-version gold_standard_v1_0

    echo
    echo "Scorer v3 completed."


    # --------------------------------------------------------
    # RQ3 deterministic hallucination evaluation
    # --------------------------------------------------------

    echo
    echo "------------------------------------------------------------"
    echo "Running deterministic hallucination evaluator v2.0"
    echo "------------------------------------------------------------"

    python "$HALLUCINATION_EVAL" \
        --run-dir "$RUN_DIR"

    echo
    echo "Hallucination evaluation v2.0 completed."


    echo
    echo "------------------------------------------------------------"
    echo "COMPLETED:"
    echo "  $RUN_NAME"
    echo "------------------------------------------------------------"

done


echo
echo "============================================================"
echo "ALL AVAILABLE EXPERIMENT 12 RUNS SCORED"
echo
echo "Runs found: $RUN_COUNT"
echo "Finished:   $(date)"
echo "============================================================"