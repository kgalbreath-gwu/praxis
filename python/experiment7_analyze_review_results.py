#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV file: {path}")

    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError("Unable to decode file with utf-8-sig, cp1252, or latin1")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def pct(count: int, total: int) -> float:
    return round((count / total) * 100, 2) if total else 0.0


def normalize_blank(value: Any) -> str:
    return str(value or "").strip()


def build_category_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    total = len(rows)
    counts = Counter(normalize_blank(r.get("final_category")) or "Unclassified" for r in rows)

    return [
        {
            "final_category": category,
            "count": count,
            "percent": pct(count, total),
        }
        for category, count in counts.most_common()
    ]


def build_decision_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    total = len(rows)
    counts = Counter(normalize_blank(r.get("reviewer_decision")) or "Unreviewed" for r in rows)

    return [
        {
            "reviewer_decision": decision,
            "count": count,
            "percent": pct(count, total),
        }
        for decision, count in counts.most_common()
    ]


def build_crosstab(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    categories = sorted(set(normalize_blank(r.get("final_category")) or "Unclassified" for r in rows))
    decisions = sorted(set(normalize_blank(r.get("reviewer_decision")) or "Unreviewed" for r in rows))

    counts: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        cat = normalize_blank(r.get("final_category")) or "Unclassified"
        dec = normalize_blank(r.get("reviewer_decision")) or "Unreviewed"
        counts[(cat, dec)] += 1

    out = []
    for cat in categories:
        row = {"final_category": cat}
        row_total = 0
        for dec in decisions:
            value = counts[(cat, dec)]
            row[dec] = value
            row_total += value
        row["total"] = row_total
        out.append(row)

    return out


def build_representative_examples(
    rows: list[dict[str, str]],
    examples_per_category: int = 5,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)

    for r in rows:
        cat = normalize_blank(r.get("final_category")) or "Unclassified"
        grouped[cat].append(r)

    out = []

    for cat, items in sorted(grouped.items()):
        items_sorted = sorted(
            items,
            key=lambda r: (
                -int(float(r.get("frequency") or 0)),
                normalize_blank(r.get("raw_entity")).lower(),
            ),
        )

        for r in items_sorted[:examples_per_category]:
            out.append({
                "final_category": cat,
                "review_id": r.get("review_id", ""),
                "raw_entity": r.get("raw_entity", ""),
                "frequency": r.get("frequency", ""),
                "reviewer_decision": r.get("reviewer_decision", ""),
                "suggested_entity_name": r.get("suggested_entity_name", ""),
                "reviewer_notes": r.get("reviewer_notes", ""),
            })

    return out


def write_markdown_summary(
    path: Path,
    *,
    category_summary: list[dict[str, Any]],
    decision_summary: list[dict[str, Any]],
    examples: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Experiment 7 Entity Review Analysis")
    lines.append("")
    lines.append("## Final Category Distribution")
    lines.append("")
    lines.append("| Final Category | Count | Percent |")
    lines.append("|---|---:|---:|")
    for r in category_summary:
        lines.append(f"| {r['final_category']} | {r['count']} | {r['percent']}% |")

    lines.append("")
    lines.append("## Reviewer Decision Distribution")
    lines.append("")
    lines.append("| Reviewer Decision | Count | Percent |")
    lines.append("|---|---:|---:|")
    for r in decision_summary:
        lines.append(f"| {r['reviewer_decision']} | {r['count']} | {r['percent']}% |")

    lines.append("")
    lines.append("## Representative Examples")
    lines.append("")
    lines.append("| Category | Review ID | Entity | Freq | Decision | Suggested Entity | Notes |")
    lines.append("|---|---|---|---:|---|---|---|")
    for r in examples:
        notes = str(r.get("reviewer_notes", "")).replace("|", "/")
        lines.append(
            f"| {r['final_category']} | {r['review_id']} | {r['raw_entity']} | "
            f"{r['frequency']} | {r['reviewer_decision']} | "
            f"{r['suggested_entity_name']} | {notes} |"
        )

    lines.append("")
    lines.append("## Draft Interpretation")
    lines.append("")
    lines.append(
        "The reviewed unresolved entities show that the dominant remaining failure mode is "
        "semantic normalization and ontology alignment rather than unsupported hallucination. "
        "A substantial portion of unresolved concepts map to existing ontology concepts through "
        "aliasing or granularity decisions, while a smaller portion represent legitimate future "
        "ontology concepts, ontology scope boundaries, or extraction failures."
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Experiment 7 entity review results."
    )
    parser.add_argument("--review-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--examples-per-category", type=int, default=5)
    args = parser.parse_args()

    review_file = Path(args.review_file)
    out_dir = Path(args.out_dir)

    rows = read_csv(review_file)

    category_summary = build_category_summary(rows)
    decision_summary = build_decision_summary(rows)
    crosstab = build_crosstab(rows)
    examples = build_representative_examples(
        rows,
        examples_per_category=args.examples_per_category,
    )

    write_csv(
        out_dir / "experiment7_final_category_summary.csv",
        category_summary,
        ["final_category", "count", "percent"],
    )

    write_csv(
        out_dir / "experiment7_reviewer_decision_summary.csv",
        decision_summary,
        ["reviewer_decision", "count", "percent"],
    )

    if crosstab:
        crosstab_fields = list(crosstab[0].keys())
        write_csv(
            out_dir / "experiment7_category_decision_crosstab.csv",
            crosstab,
            crosstab_fields,
        )

    write_csv(
        out_dir / "experiment7_representative_examples.csv",
        examples,
        [
            "final_category",
            "review_id",
            "raw_entity",
            "frequency",
            "reviewer_decision",
            "suggested_entity_name",
            "reviewer_notes",
        ],
    )

    write_markdown_summary(
        out_dir / "experiment7_entity_review_summary.md",
        category_summary=category_summary,
        decision_summary=decision_summary,
        examples=examples,
    )

    print(f"Read {len(rows):,} reviewed rows")
    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()