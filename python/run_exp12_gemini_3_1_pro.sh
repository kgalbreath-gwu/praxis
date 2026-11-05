#!/usr/bin/env bash
set -euo pipefail

# Experiment 12 — Gemini 3.1 Pro Preview
# 3 domain-adaptive runs + 3 generic runs

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env

PYTHON_DIR="$HOME/repos/praxis/python"
SCRIPT="$PYTHON_DIR/ontology_corpus_induction_v1_11.py"

EXPERIMENT_ROOT="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic"
PATENT_SELECTION_FILE="$EXPERIMENT_ROOT/corpus_selection.json"
GOLD_DIR="/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"

cd "$PYTHON_DIR"

# Verify prerequisites before launching paid API calls.
[[ -f "$SCRIPT" ]] || { echo "Missing pipeline: $SCRIPT"; exit 1; }
[[ -f "$PATENT_SELECTION_FILE" ]] || { echo "Missing corpus selection"; exit 1; }
[[ -d "$GOLD_DIR" ]] || { echo "Missing gold standard"; exit 1; }

echo "============================================================"
echo "Experiment 12 — Gemini 3.1 Pro Preview"
echo "============================================================"
echo "Pipeline:           v1.11"
echo "Model:              gemini-3.1-pro-preview"
echo "Corpus:             50 patents, seed 42"
echo "Runs:               3 domain-adaptive + 3 generic"
echo "Discovery tokens:   20000"
echo "Curation tokens:    40000"
echo "Relation partition: 250"
echo "============================================================"

run_experiment() {
    local condition="$1"
    local run_number="$2"

    echo
    echo "============================================================"
    echo "Starting ${condition} run ${run_number} at $(date)"
    echo "============================================================"

    python -u "$SCRIPT" \
        --experiment-name exp12_domain_adaptive_v_generic \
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
        --experiments-root "$EXPERIMENT_ROOT" \
        --gold-dir "$GOLD_DIR" \
        --max-output-tokens-discovery 20000 \
        --max-output-tokens-curation 40000 \
        --curation-relation-partition-size 250 \
        --notes "Experiment 12 Gemini 3.1 Pro ${condition} run ${run_number}"

    echo "Completed ${condition} run ${run_number} at $(date)"
}

for run in 1 2 3; do
    run_experiment domain_adaptive "$run"
done

for run in 1 2 3; do
    run_experiment generic "$run"
done

echo
echo "============================================================"
echo "All six Gemini Experiment 12 runs completed: $(date)"
echo "============================================================"