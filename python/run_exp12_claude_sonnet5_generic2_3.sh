#!/usr/bin/env bash
set -euo pipefail

# Experiment 12 - Claude Sonnet 5
# Remaining runs only: Generic Run 2 and Generic Run 3

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate praxis_env
cd "$HOME/repos/praxis/python"

SCRIPT="$HOME/repos/praxis/python/ontology_corpus_induction_v1_11.py"
EXPERIMENT_ROOT="/home/kevin/gx10_share/praxis/data/experiments/exp12_domain_adaptive_v_generic"
PATENT_SELECTION_FILE="$EXPERIMENT_ROOT/corpus_selection.json"

PROVIDER="anthropic"
MODEL="claude-sonnet-5"
DISCOVERY_TOKENS=20000
CURATION_TOKENS=40000
RELATION_PARTITION_SIZE=250

echo "============================================================"
echo "Experiment 12 - Claude Sonnet 5 - Generic Runs 2 and 3"
echo "============================================================"
echo "Script:                  $SCRIPT"
echo "Provider:                $PROVIDER"
echo "Model:                   $MODEL"
echo "Prompt condition:        generic"
echo "Discovery token ceiling: $DISCOVERY_TOKENS"
echo "Curation token ceiling:  $CURATION_TOKENS"
echo "Relation partition size: $RELATION_PARTITION_SIZE"
echo "Patent selection file:   $PATENT_SELECTION_FILE"
echo "============================================================"

run_generic () {
    local run_number="$1"

    echo
    echo "============================================================"
    echo "Starting Claude Sonnet 5 Generic Run ${run_number}"
    echo "============================================================"

    python -u "$SCRIPT"         --provider "$PROVIDER"         --model "$MODEL"         --prompt-condition generic         --patent-selection-file "$PATENT_SELECTION_FILE"         --max-output-tokens-discovery "$DISCOVERY_TOKENS"         --max-output-tokens-curation "$CURATION_TOKENS"         --curation-relation-partition-size "$RELATION_PARTITION_SIZE"

    echo
    echo "============================================================"
    echo "Completed Claude Sonnet 5 Generic Run ${run_number}"
    echo "============================================================"
}

run_generic 2
run_generic 3

echo
echo "============================================================"
echo "Claude Sonnet 5 Experiment 12 runs complete."
echo "Completed by this wrapper: Generic2, Generic3"
echo "============================================================"
