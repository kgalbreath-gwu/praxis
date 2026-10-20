#!/usr/bin/env bash
set -euo pipefail

EMAIL="kevin.galbreath@gmail.com"
MODEL="gemini-3.1-pro-preview"
PROMPTING="Domain-Adapted"

send_email() {
    local run_num="$1"
    local status="$2"
    local message="$3"

    echo "$message" | \
    mail -s "Exp 11 - ${MODEL} ${PROMPTING} - Run ${run_num} ${status}" "$EMAIL"
}

run_experiment() {
    local run_num="$1"
    shift

    local start_time
    local end_time

    start_time=$(date)

    echo "======================================"
    echo "Starting Run ${run_num} of 3"
    echo "Started: ${start_time}"
    echo "======================================"

    if "$@"; then

        end_time=$(date)

        send_email \
            "$run_num" \
            "COMPLETE" \
            "Exp 11

Model: ${MODEL}
Prompting: ${PROMPTING}
Run: ${run_num} of 3
Status: SUCCESS

Started: ${start_time}
Completed: ${end_time}

Run ${run_num} completed successfully."

        echo "Run ${run_num} completed successfully."

    else

        exit_code=$?
        end_time=$(date)

        send_email \
            "$run_num" \
            "FAILED" \
            "Exp 11

Model: ${MODEL}
Prompting: ${PROMPTING}
Run: ${run_num} of 3
Status: FAILED
Exit code: ${exit_code}

Started: ${start_time}
Failed: ${end_time}

The remaining runs were NOT started.
Check the experiment log for details."

        echo "Run ${run_num} FAILED with exit code ${exit_code}."
        exit "$exit_code"
    fi
}

run_experiment 1 \
python ontology_corpus_induction_v1_6.py \
  --experiment-name exp11_domain_adaptive_v_generic \
  --provider google \
  --model gemini-3.1-pro-preview \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --prompt-condition domain_adaptive \
  --discovery-mode batch \
  --sample-size 50 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 24000 \
  --max-output-tokens-curation 48000 \
  --notes "Experiment 11: Gemini 3.1 Pro Preview generic prompting, replicate 1" \
  --patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp11_domain_adaptive_v_generic/corpus_selection.json

run_experiment 2 \
python ontology_corpus_induction_v1_6.py \
  --experiment-name exp11_domain_adaptive_v_generic \
  --provider google \
  --model gemini-3.1-pro-preview \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --prompt-condition domain_adaptive \
  --discovery-mode batch \
  --sample-size 50 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 24000 \
  --max-output-tokens-curation 48000 \
  --notes "Experiment 11: Gemini 3.1 Pro Preview generic prompting, replicate 2" \
  --patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp11_domain_adaptive_v_generic/corpus_selection.json

run_experiment 3 \
python ontology_corpus_induction_v1_6.py \
  --experiment-name exp11_domain_adaptive_v_generic \
  --provider google \
  --model gemini-3.1-pro-preview \
  --gold-dir /home/kevin/repos/praxis/gold_standard/gold_standard_v0_4 \
  --prompt-condition domain_adaptive \
  --discovery-mode batch \
  --sample-size 50 \
  --sample-seed 42 \
  --batch-size 10 \
  --claims-to-use 2 \
  --chunks-to-use 2 \
  --max-output-tokens-discovery 24000 \
  --max-output-tokens-curation 48000 \
  --notes "Experiment 11: Gemini 3.1 Pro Preview generic prompting, replicate 3" \
  --patent-selection-file /home/kevin/gx10_share/praxis/data/experiments/exp11_domain_adaptive_v_generic/corpus_selection.json

echo
echo "======================================"
echo "All three runs completed: $(date)"
echo "======================================"