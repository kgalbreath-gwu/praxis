
#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inventory ontology induction experiment runs."
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder containing corpus_run_* directories",
    )
    return parser.parse_args()


def load_json(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"WARNING: Cannot read {path}: {exc}")
        return None


def first_value(*values):
    return next(
        (v for v in values if v is not None and v != ""),
        None,
    )


def score_status(path):
    data = load_json(path)
    return "Yes" if isinstance(data, dict) else "No"


def main():
    args = parse_args()
    root = args.folder.expanduser().resolve()

    if not root.is_dir():
        raise SystemExit(
            f"ERROR: Directory does not exist: {root}"
        )

    rows = []

    for run in sorted(root.rglob("corpus_run_*")):
        if not run.is_dir():
            continue

        summary = load_json(run / "run_summary.json") or {}
        config = load_json(run / "corpus_selection.json") or {}
        audit = load_json(
            run / "final_ontology/recovery_audit.json"
        )

        original_ontology = (
            run / "final_ontology/ontology_output.json"
        )
        recovered_ontology = (
            run / "final_ontology/ontology_output_recovered.json"
        )

        original_scoring = (
            run / "scoring/scoring_summary.json"
        )
        recovered_scoring = (
            run / "analysis/recovered_scoring/scoring_summary.json"
        )

        original_h3 = (
            run / "hallucination_scoring_v2_0/"
            "hallucination_summary.json"
        )
        recovered_h3 = (
            run / "analysis/recovered_hallucination_scoring/"
            "hallucination_summary.json"
        )

        model = first_value(
            summary.get("model"),
            config.get("model"),
            audit.get("model") if isinstance(audit, dict) else None,
        ) or "Unknown"

        condition = first_value(
            summary.get("prompt_condition"),
            config.get("prompt_condition"),
            audit.get("prompt_condition")
            if isinstance(audit, dict) else None,
        ) or "Unknown"

        normal_complete = (
            isinstance(load_json(original_ontology), dict)
            and isinstance(
                load_json(run / "run_summary.json"), dict
            )
        )

        recovered_complete = (
            isinstance(audit, dict)
            and isinstance(load_json(recovered_ontology), dict)
            and isinstance(
                load_json(
                    run / "final_ontology/"
                    "rehydration_metadata_recovered.json"
                ),
                dict,
            )
        )

        if normal_complete:
            completion = "Complete"
        elif recovered_complete:
            completion = "Recovered"
        else:
            completion = "Incomplete"

        if recovered_complete and not normal_complete:
            scoring_path = recovered_scoring
            h3_path = recovered_h3
        else:
            scoring_path = original_scoring
            h3_path = original_h3

        rows.append({
            "run": str(run.relative_to(root)),
            "model": model,
            "condition": condition,
            "completion": completion,
            "scored": score_status(scoring_path),
            "hallucination_scored": score_status(h3_path),
        })

    if not rows:
        raise SystemExit(
            f"No corpus_run_* directories found in or below {root}"
        )

    headers = [
        ("run", "Run Directory"),
        ("model", "Model"),
        ("condition", "Condition"),
        ("completion", "Completion"),
        ("scored", "F1 Scored"),
        ("hallucination_scored", "H3 Scored"),
    ]

    widths = {
        key: max(
            len(label),
            *(len(str(row[key])) for row in rows),
        )
        for key, label in headers
    }

    separator_width = (
        sum(widths.values()) + 3 * (len(headers) - 1)
    )

    print()
    print(f"EXPERIMENT RUN INVENTORY — {root.name}")
    print("=" * separator_width)

    print(" | ".join(
        label.ljust(widths[key])
        for key, label in headers
    ))
    print("-" * separator_width)

    for row in rows:
        print(" | ".join(
            str(row[key]).ljust(widths[key])
            for key, _ in headers
        ))

    print()
    print(f"Total runs:          {len(rows)}")
    print(
        f"Complete:            "
        f"{sum(r['completion'] == 'Complete' for r in rows)}"
    )
    print(
        f"Recovered:           "
        f"{sum(r['completion'] == 'Recovered' for r in rows)}"
    )
    print(
        f"Incomplete:          "
        f"{sum(r['completion'] == 'Incomplete' for r in rows)}"
    )
    print(
        f"F1 scored:           "
        f"{sum(r['scored'] == 'Yes' for r in rows)}"
    )
    print(
        f"Hallucination scored:"
        f"{sum(r['hallucination_scored'] == 'Yes' for r in rows):>5}"
    )

    output = root / "run_inventory.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[key for key, _ in headers],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved to: {output}")


if __name__ == "__main__":
    main()
