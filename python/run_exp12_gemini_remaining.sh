
#!/usr/bin/env bash
set -euo pipefail

# Experiment 12: Remaining Gemini 3.1 Pro Preview runs
# Domain-adaptive run 3, followed by generic runs 1-3.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

PYTHON_DIR="$HOME/repos/praxis/python"
SCRIPT="$PYTHON_DIR/ontology_corpus_induction_v1_11_1.py"

EXPERIMENTS_ROOT="/home/kevin/gx10_share/praxis/data/experiments"
EXPERIMENT_NAME="exp12_domain_adaptive_v_generic"
EXPERIMENT_DIR="$EXPERIMENTS_ROOT/$EXPERIMENT_NAME"

PATENT_SELECTION_FILE="$EXPERIMENT_DIR/corpus_selection.json"
GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

cd "$PYTHON_DIR"

[[ -f "$SCRIPT" ]] || {
    echo "ERROR: Pipeline not found: $SCRIPT"
    exit 1
}

[[ -f "$PATENT_SELECTION_FILE" ]] || {
    echo "ERROR: Corpus selection file not found"
    exit 1
}

[[ -d "$GOLD_DIR" ]] || {
    echo "ERROR: Gold standard directory not found"
    exit 1
}

run_experiment() {
    local condition="$1"
    local run_number="$2"

    echo
    echo "=================================================="
    echo "Experiment 12 - Gemini 3.1 Pro Preview"
    echo "Condition: $condition"
    echo "Run: $run_number"
    echo "Pipeline: v1.11.1"
    echo "Started: $(date)"
    echo "=================================================="

    python -u "$SCRIPT" \
        --experiment-name "$EXPERIMENT_NAME" \
        --provider google \
        --model gemini-3.1-pro-preview \
        --prompt-condition "$condition" \
        --discovery-mode batch \
        --sample-size 50 \
        --sample-seed 42 \
        --batch-size 10 \
        --claims-to-use 2 \
        --chunks-to-use 2 \
        --patent-selection-file "$PATENT_SELECTION_FILE" \
        --experiments-root "$EXPERIMENTS_ROOT" \
        --gold-dir "$GOLD_DIR" \
        --max-output-tokens-discovery 20000 \
        --max-output-tokens-curation 40000 \
        --curation-relation-partition-size 250 \
        --notes "Experiment 12 Gemini 3.1 Pro $condition run $run_number - pipeline v1.11.1"

    echo
    echo "Completed: $condition run $run_number"
    echo "Finished: $(date)"
}

run_experiment domain_adaptive 3

for run in 1 2 3; do
    run_experiment generic "$run"
done

echo
echo "=================================================="
echo "All remaining Gemini Experiment 12 runs completed."
echo "Finished: $(date)"
echo "=================================================="
