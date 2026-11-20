
#!/usr/bin/env python3
"""Extend a frozen Praxis patent corpus without changing its parent selection."""

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def eligible_patents(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Patent data root not found: {root}")
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "source.json").is_file()
    )


def validate_parent(parent):
    selected = parent.get("selected_patents")
    batches = parent.get("patent_batches")
    if not isinstance(selected, list) or not selected:
        raise ValueError("Parent selected_patents is missing or empty")
    if not all(isinstance(x, str) and x for x in selected):
        raise ValueError("Parent contains invalid patent IDs")
    if len(selected) != len(set(selected)):
        raise ValueError("Parent contains duplicate patent IDs")
    if parent.get("sample_size") != len(selected):
        raise ValueError("Parent sample_size does not match selected patents")
    if not isinstance(batches, list):
        raise ValueError("Parent patent_batches is missing")
    flattened = []
    for batch in batches:
        flattened.extend(batch["patent_ids"])
    if flattened != selected:
        raise ValueError("Parent batches do not match selected_patents order")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-selection", type=Path, required=True)
    parser.add_argument("--patent-data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument(
        "--experiment-name",
        default="exp15_domain_adaptive_v_generic",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1 or args.target_size < 1:
        parser.error("Target size and batch size must be positive")

    parent = load_json(args.parent_selection)
    original = validate_parent(parent)
    parent_count = len(original)

    if args.target_size <= parent_count:
        parser.error("Target size must exceed the parent corpus size")

    all_ids = eligible_patents(args.patent_data_root)
    eligible_set = set(all_ids)

    missing = sorted(set(original) - eligible_set)
    if missing:
        raise ValueError(
            f"{len(missing)} parent patents are missing from the eligible pool: "
            f"{missing[:10]}"
        )

    remaining = [pid for pid in all_ids if pid not in set(original)]
    additional_count = args.target_size - parent_count

    if len(remaining) < additional_count:
        raise ValueError(
            f"Need {additional_count} additional patents, "
            f"but only {len(remaining)} are eligible"
        )

    additional = random.Random(args.seed).sample(
        remaining, additional_count
    )
    selected = original + additional

    batches = [
        {
            "batch_id": f"batch_{i // args.batch_size + 1:03d}",
            "patent_ids": selected[i:i + args.batch_size],
        }
        for i in range(0, len(selected), args.batch_size)
    ]

    # Final integrity checks
    assert len(selected) == args.target_size
    assert len(selected) == len(set(selected))
    assert selected[:parent_count] == original
    assert set(selected).issubset(eligible_set)
    assert [
        pid for batch in batches for pid in batch["patent_ids"]
    ] == selected

    selection = {
        "experiment_name": args.experiment_name,
        "sample_seed": args.seed,
        "sample_size": args.target_size,
        "batch_size": args.batch_size,
        "selected_patents": selected,
        "patent_batches": batches,
        "parent_experiment": parent.get("experiment_name"),
        "parent_patent_count": parent_count,
        "additional_patent_count": additional_count,
    }

    manifest = {
        "experiment_name": args.experiment_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_method": (
            "Preserve parent selection order; enumerate sorted eligible "
            "patent directories containing source.json; exclude parent IDs; "
            "sample additional IDs with random.Random(seed).sample"
        ),
        "sample_seed": args.seed,
        "target_size": args.target_size,
        "batch_size": args.batch_size,
        "parent_selection_path": str(args.parent_selection.resolve()),
        "parent_selection_sha256": sha256_file(args.parent_selection),
        "parent_patent_count": parent_count,
        "eligible_patent_count": len(all_ids),
        "eligible_pool_sha256": sha256_json(all_ids),
        "additional_patent_count": additional_count,
        "additional_patents_sha256": sha256_json(additional),
        "selection_sha256": sha256_json(selection),
        "patent_data_root": str(args.patent_data_root.resolve()),
    }

    output = args.output
    manifest_path = output.with_name(
        output.stem + "_provenance.json"
    )

    for path in (output, manifest_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {path}. Use --overwrite explicitly."
            )

    output.parent.mkdir(parents=True, exist_ok=True)

    # Write manifest first; selection last, so the selection file marks
    # the completion of a successful two-file write.
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    output.write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )

    print("Frozen corpus selection created")
    print("--------------------------------")
    print(f"Parent patents:      {parent_count}")
    print(f"Additional patents:  {additional_count}")
    print(f"Total patents:       {len(selected)}")
    print(f"Eligible pool:       {len(all_ids)}")
    print(f"Discovery batches:   {len(batches)}")
    print(f"Seed:                {args.seed}")
    print(f"Selection:           {output}")
    print(f"Provenance:          {manifest_path}")
    print(f"Selection SHA-256:   {manifest['selection_sha256']}")


if __name__ == "__main__":
    main()
