from pathlib import Path
import subprocess
import json
import sys
import os
from datetime import datetime

EXPERIMENT_ROOT = Path("/home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents")

# RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# BATCH_ROOT = (
#     EXPERIMENT_ROOT / f"batch_{RUN_TIMESTAMP}"
# )

# BATCH_ROOT.mkdir(parents=True, exist_ok=True)

BATCH_ROOT = Path("/home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents/batch_20260602_192856")

ONTOLOGY_SCRIPT = Path("/home/kevin/repos/praxis/Python/ontology_extraction_v1.py")
GOLD_DIR = Path("/home/kevin/gx10_share/praxis/gold_standard_v0_1")
SCORER_SCRIPT = Path("/home/kevin/repos/praxis/Python/score_ontology_output.py")
AGGREGATOR_SCRIPT = Path("/home/kevin/repos/praxis/Python/aggregate_scoring_results_v2.py")
AGGREGATE_OUT_DIR = BATCH_ROOT / "aggregate"

# 1. Run extraction
env = os.environ.copy()
env["EXPERIMENT_OUTPUT_ROOT"] = str(BATCH_ROOT)

# print("Running ontology extraction...")

# subprocess.run(
#     [
#         sys.executable,
#         str(ONTOLOGY_SCRIPT)
#     ],
#     check=True,
#     cwd=ONTOLOGY_SCRIPT.parent,
#     env=env
# )

# print("Ontology extraction completed.")

# print("Running scoring...")

# # 2. Score every ontology_output.json
# for ontology_output in BATCH_ROOT.glob("*/ontology_output.json"):
#     run_dir = ontology_output.parent
#     score_dir = run_dir / "scoring"

#     subprocess.run(
#         [
#             sys.executable,
#             str(SCORER_SCRIPT),
#             "--gold-dir", str(GOLD_DIR),
#             "--llm-output", str(ontology_output),
#             "--out-dir", str(score_dir),
#         ],
#         check=True
#     )

#     print(f"Scored: {ontology_output}")

# print("Scoring completed.")

print("Aggregating results...")

# 3. Aggregate scoring results
subprocess.run(
    [
        sys.executable,
        str(AGGREGATOR_SCRIPT),
        "--experiment-root", str(BATCH_ROOT),
        "--gold-dir", str(GOLD_DIR),
        "--out-dir", str(AGGREGATE_OUT_DIR),
    ],
    check=True
)

print(f"Aggregated results written to: {AGGREGATE_OUT_DIR}")

print("All done!")