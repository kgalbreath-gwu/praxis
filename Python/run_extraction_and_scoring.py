from pathlib import Path
import subprocess
import json
import sys

EXPERIMENT_ROOT = Path("/home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents")
ONTOLOGY_SCRIPT = Path("/home/kevin/repos/praxis/Python/ontology_extraction_v1.py")
GOLD_DIR = Path("/home/kevin/gx10_share/praxis/gold_standard_v0_1")
SCORER_SCRIPT = Path("/home/kevin/repos/praxis/Python/score_ontology_output.py")

# 1. Run extraction
subprocess.run(
    [
        sys.executable,
        str(ONTOLOGY_SCRIPT)
    ],
    check=True,
    cwd=ONTOLOGY_SCRIPT.parent
)

# 2. Score every ontology_output.json
for ontology_output in EXPERIMENT_ROOT.glob("*/ontology_output.json"):
    run_dir = ontology_output.parent
    score_dir = run_dir / "scoring"

    subprocess.run(
        [
            sys.executable,
            str(SCORER_SCRIPT),
            "--gold-dir", str(GOLD_DIR),
            "--llm-output", str(ontology_output),
            "--out-dir", str(score_dir),
        ],
        check=True
    )

    print(f"Scored: {ontology_output}")