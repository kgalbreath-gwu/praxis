import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

experiments = Path(
    "/home/kevin/gx10_share/praxis/data/experiments"
)

exp12 = experiments / "exp12_domain_adaptive_v_generic"
output = experiments / "exp14_domain_adaptive_v_generic" / "corpus_selection_125.json"

patent_root_value = os.getenv("PATENT_DATA_ROOT")
if not patent_root_value:
    raise RuntimeError("PATENT_DATA_ROOT is not configured")

patent_root = Path(patent_root_value)

# Find and verify original Experiment 12 selections.
selection_files = sorted(exp12.rglob("corpus_selection.json"))
if not selection_files:
    raise RuntimeError("No Experiment 12 selection files found")

original = None

for path in selection_files:
    data = json.loads(path.read_text())
    patents = data["selected_patents"]

    if len(patents) != 50 or len(set(patents)) != 50:
        raise RuntimeError(f"Invalid 50-patent selection: {path}")

    if original is None:
        original = patents
    elif set(original) != set(patents):
        raise RuntimeError(
            f"Experiment 12 selections disagree: {path}"
        )

# Find eligible source patents.
available = sorted(
    p.name for p in patent_root.iterdir()
    if p.is_dir() and (p / "source.json").is_file()
)

missing = set(original) - set(available)
if missing:
    raise RuntimeError(f"Missing original patents: {sorted(missing)}")

eligible = sorted(set(available) - set(original))
if len(eligible) < 75:
    raise RuntimeError("Fewer than 75 additional patents available")

# Deterministic extension of the original corpus.
additional = random.Random(42).sample(eligible, 75)
selected = original + additional

batches = [
    {
        "batch_id": f"batch_{i // 10 + 1:03d}",
        "patent_ids": selected[i:i + 10]
    }
    for i in range(0, len(selected), 10)
]

payload = {
    "experiment_name": "exp14_domain_adaptive_v_generic",
    "sample_seed": 42,
    "sample_size": 125,
    "batch_size": 10,
    "selected_patents": selected,
    "patent_batches": batches,
    "parent_experiment": "exp12_domain_adaptive_v_generic",
    "parent_patent_count": 50,
    "additional_patent_count": 75
}

assert len(selected) == len(set(selected)) == 125
assert set(original).issubset(selected)

output.parent.mkdir(parents=True, exist_ok=True)

if output.exists():
    raise RuntimeError(f"Refusing to overwrite frozen corpus: {output}")

output.write_text(json.dumps(payload, indent=2) + "\n")

print("Frozen selection:", output)
print("Original Experiment 12 patents:", len(original))
print("Additional patents:", len(additional))
print("Total patents:", len(selected))
print("Discovery batches:", len(batches))
print("Nested corpus verified.")