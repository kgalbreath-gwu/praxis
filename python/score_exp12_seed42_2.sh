#!/usr/bin/env bash
set -uo pipefail

PYTHON_DIR="$HOME/repos/praxis/python"
SEED_DIR="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic/seed42"
GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

LOG_FILE="$SEED_DIR/score_all_runs.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "Experiment 12 - Score All Seed42 Runs"
echo "Started: $(date)"
echo "============================================================"

completed=0
failed=0
skipped=0

while IFS= read -r -d '' ontology_file; do

    RUN_DIR="$(dirname "$(dirname "$ontology_file")")"
    RUN_NAME="${RUN_DIR#"$SEED_DIR"/}"

    echo
    echo "============================================================"
    echo "Scoring: $RUN_NAME"
    echo "============================================================"

    mkdir -p "$RUN_DIR/scoring"

    if ! python -u "$PYTHON_DIR/score_ontology_output_v3.py" \
        --gold-dir "$GOLD_DIR" \
        --llm-output "$ontology_file" \
        --out-dir "$RUN_DIR/scoring" \
        --ontology-version gold_standard_v1_0; then

        echo "ERROR: Entity/relation scoring failed: $RUN_NAME"
        ((failed+=1))
        continue
    fi

    if ! python -u "$PYTHON_DIR/evaluate_hallucination_v2_0.py" \
        --run-dir "$RUN_DIR"; then

        echo "ERROR: Hallucination evaluation failed: $RUN_NAME"
        ((failed+=1))
        continue
    fi

    echo "SUCCESS: $RUN_NAME"
    ((completed+=1))

done < <(
    find "$SEED_DIR" \
        -type f \
        -path '*/final_ontology/ontology_output.json' \
        -print0 | sort -z
)

echo
echo "============================================================"
echo "Scoring Summary"
echo "============================================================"
echo "Completed: $completed"
echo "Failed:    $failed"
echo "Finished:  $(date)"
echo "============================================================"