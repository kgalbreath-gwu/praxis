import json
from pathlib import Path

run_files = list(
    Path(
        "/home/kevin/gx10_share/praxis/data/"
        "experiments/exp10_model_comparison"
    ).rglob("corpus_selection.json")
)

selections = []

for path in run_files:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    selections.append(
        {
            "path": str(path),
            "patent_ids": payload.get("patent_ids"),
            "patent_batches": payload.get(
                "patent_batches"
            ),
        }
    )

reference = selections[0]

for selection in selections[1:]:
    same_ids = (
        selection["patent_ids"]
        == reference["patent_ids"]
    )
    same_batches = (
        selection["patent_batches"]
        == reference["patent_batches"]
    )

    print(selection["path"])
    print("  same patent IDs:", same_ids)
    print("  same batches:   ", same_batches)