from pathlib import Path
import shutil
import subprocess
import json
import sys
import os
from datetime import datetime

EXPERIMENTS_ROOT = Path("/home/kevin/gx10_share/praxis/data/experiments")

EXPERIMENT_NAME = "exp6_frozen_v0_4_sampling_size_stability/seed42"
EXPERIMENT_ROOT = EXPERIMENTS_ROOT / EXPERIMENT_NAME

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

BATCH_ROOT = (
    EXPERIMENT_ROOT / f"batch_{RUN_TIMESTAMP}"
)

BATCH_ROOT.mkdir(parents=True, exist_ok=True)

ONTOLOGY_SCRIPT = Path("/home/kevin/repos/praxis/Python/ontology_extraction_v2.py")
ONTOLOGY_VERSION = "gold_standard_v0_4"
GOLD_DIR = Path("/home/kevin/gx10_share/praxis/gold_standard_v0_4")
SCORER_SCRIPT = Path("/home/kevin/repos/praxis/Python/score_ontology_output.py")
AGGREGATOR_SCRIPT = Path("/home/kevin/repos/praxis/Python/aggregate_scoring_results_v2.py")
AGGREGATE_OUT_DIR = BATCH_ROOT / "aggregate"

SAMPLE_SIZE = 50
SAMPLE_SEED = 42
CLAIMS_TO_USE = 2
CHUNKS_TO_USE = 2
MAX_OUTPUT_TOKENS = 1200
PROMPT_VERSION = "v4_relation_guided"

shutil.copytree(
    GOLD_DIR,
    BATCH_ROOT / "ontology_snapshot"
)

# 1. Run extraction
env = os.environ.copy()
env["EXPERIMENT_OUTPUT_ROOT"] = str(BATCH_ROOT)

print("Running ontology extraction...")

subprocess.run(
    [
        sys.executable,
        str(ONTOLOGY_SCRIPT),
        "--sample-size", str(SAMPLE_SIZE),
        "--sample-seed", str(SAMPLE_SEED),
        "--claims-to-use", str(CLAIMS_TO_USE),
        "--chunks-to-use", str(CHUNKS_TO_USE),
        "--max-output-tokens", str(MAX_OUTPUT_TOKENS),
        "--prompt-version", str(PROMPT_VERSION),
        "--experiment-name", str(EXPERIMENT_NAME)
    ],
    check=True,
    cwd=ONTOLOGY_SCRIPT.parent,
    env=env
)

print("Ontology extraction completed.")

print("Running scoring...")

# 2. Score every ontology_output.json
for ontology_output in BATCH_ROOT.glob("*/ontology_output.json"):
    run_dir = ontology_output.parent
    score_dir = run_dir / "scoring"

    subprocess.run(
        [
            sys.executable,
            str(SCORER_SCRIPT),
            "--gold-dir", str(GOLD_DIR),
            "--llm-output", str(ontology_output),
            "--out-dir", str(score_dir),
            "--ontology-version", ONTOLOGY_VERSION
        ],
        check=True
    )

    print(f"Scored: {ontology_output}")

print("Scoring completed.")

print("Aggregating results...")

# 3. Aggregate scoring results
subprocess.run(
    [
        sys.executable,
        str(AGGREGATOR_SCRIPT),
        "--experiment-root", str(BATCH_ROOT),
        "--gold-dir", str(GOLD_DIR),
        "--out-dir", str(AGGREGATE_OUT_DIR),
        "--ontology-version", ONTOLOGY_VERSION
    ],
    check=True
)

print(f"Aggregated results written to: {AGGREGATE_OUT_DIR}")

print("All done!")