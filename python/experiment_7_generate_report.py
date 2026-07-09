#!/usr/bin/env python3
"""
experiment7_generate_report.py

Generates a PDF report for Experiment 7 semantic failure analysis.

Expected inputs from experiment7_analyze_review_results.py:
  - experiment7_final_category_summary.csv
  - experiment7_reviewer_decision_summary.csv
  - experiment7_category_decision_crosstab.csv
  - experiment7_representative_examples.csv
  - experiment7_entity_review_summary.md  (optional)

Typical usage:
  python experiment7_generate_report.py \
    --analysis-dir /home/kevin/gx10_share/praxis/data/experiments/exp7_semantic_failure_analysis/entity_review/analysis \
    --out-file /home/kevin/gx10_share/praxis/data/experiments/exp7_semantic_failure_analysis/Experiment7_Report.pdf
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


# =========================================================
# CSV helpers
# =========================================================

def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV file: {path}")

    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "Unable to decode file with utf-8-sig, cp1252, or latin1"
    )


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def fmt_pct(value: Any) -> str:
    return f"{safe_float(value):.1f}%"


def escape_text(value: Any) -> str:
    text = str(value or "")
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# =========================================================
# Report helpers
# =========================================================

def add_paragraph(story: list[Any], text: str, styles: dict[str, ParagraphStyle], style: str = "BodySmall") -> None:
    story.append(Paragraph(text, styles[style]))


def add_section(story: list[Any], title: str, styles: dict[str, ParagraphStyle]) -> None:
    story.append(Paragraph(title, styles["Section"]))


def make_table(
    rows: list[list[Any]],
    col_widths: list[int] | None = None,
    header: bool = True,
    font_size: int = 8,
) -> Table:
    table = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)

    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
    ]

    if header:
        style.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])

    table.setStyle(TableStyle(style))
    return table


def top_examples_by_category(
    examples: list[dict[str, str]],
    max_per_category: int = 4,
) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = {}

    for row in examples:
        category = row.get("final_category", "Unclassified") or "Unclassified"
        grouped.setdefault(category, []).append(row)

    selected: list[dict[str, str]] = []

    for category in sorted(grouped):
        rows = sorted(
            grouped[category],
            key=lambda r: (
                -safe_int(r.get("frequency")),
                str(r.get("raw_entity", "")).lower(),
            ),
        )
        selected.extend(rows[:max_per_category])

    return selected


def build_category_table(rows: list[dict[str, str]]) -> Table:
    table_rows = [["Final Category", "Count", "Percent"]]

    for row in rows:
        table_rows.append([
            escape_text(row.get("final_category", "")),
            row.get("count", ""),
            fmt_pct(row.get("percent", "")),
        ])

    return make_table(table_rows, col_widths=[230, 80, 80])


def build_decision_table(rows: list[dict[str, str]]) -> Table:
    table_rows = [["Reviewer Decision", "Count", "Percent"]]

    for row in rows:
        table_rows.append([
            escape_text(row.get("reviewer_decision", "")),
            row.get("count", ""),
            fmt_pct(row.get("percent", "")),
        ])

    return make_table(table_rows, col_widths=[230, 80, 80])


def build_examples_table(rows: list[dict[str, str]]) -> Table:
    table_rows = [["Category", "Review ID", "Entity", "Freq", "Decision", "Notes"]]

    for row in rows:
        table_rows.append([
            escape_text(row.get("final_category", "")),
            escape_text(row.get("review_id", "")),
            escape_text(row.get("raw_entity", "")),
            row.get("frequency", ""),
            escape_text(row.get("reviewer_decision", "")),
            escape_text(row.get("reviewer_notes", ""))[:180],
        ])

    return make_table(
        table_rows,
        col_widths=[95, 65, 120, 35, 95, 130],
        font_size=7,
    )


def build_crosstab_table(rows: list[dict[str, str]]) -> Table:
    if not rows:
        return make_table([["No crosstab rows found"]], header=False)

    fieldnames = list(rows[0].keys())
    table_rows = [fieldnames]

    for row in rows:
        table_rows.append([row.get(field, "") for field in fieldnames])

    # Keep widths compact; this table can be wide.
    widths = [95] + [50 for _ in fieldnames[1:]]
    return make_table(table_rows, col_widths=widths, font_size=6)


def derive_key_findings(category_summary: list[dict[str, str]]) -> list[str]:
    counts = {
        row.get("final_category", ""): safe_int(row.get("count"))
        for row in category_summary
    }
    total = sum(counts.values())

    normalization = counts.get("Normalization", 0)
    ontology_gap = counts.get("Ontology Gap", 0)
    ontology_scope = (
        counts.get("Ontology Scope", 0)
        + counts.get("Ontology Boundary", 0)
        + counts.get("Out-of-Scope", 0)
    )
    extraction_failure = counts.get("Extraction Failure", 0)
    hallucination = counts.get("Hallucination", 0)

    findings = []

    if total:
        findings.append(
            f"Reviewed {total} unresolved entity terms from the frozen Experiment 6 evaluation output."
        )

        findings.append(
            f"Normalization-related issues accounted for {normalization} terms "
            f"({(normalization / total) * 100:.1f}%), making semantic normalization the largest observed failure category."
        )

        findings.append(
            f"Ontology gaps accounted for {ontology_gap} terms "
            f"({(ontology_gap / total) * 100:.1f}%), indicating that the frozen ontology omits some legitimate in-scope concepts."
        )

        findings.append(
            f"Ontology scope or boundary decisions accounted for {ontology_scope} terms "
            f"({(ontology_scope / total) * 100:.1f}%), showing that some extracted concepts are valid but outside the intended benchmark scope."
        )

        findings.append(
            f"Extraction failures accounted for {extraction_failure} terms "
            f"({(extraction_failure / total) * 100:.1f}%)."
        )

        if hallucination:
            findings.append(
                f"Hallucinations accounted for {hallucination} terms "
                f"({(hallucination / total) * 100:.1f}%)."
            )
        else:
            findings.append(
                "No reviewed terms were categorized as unsupported hallucinations, suggesting that most remaining failures are ontology-alignment issues rather than unsupported invention."
            )

    return findings


# =========================================================
# Report generation
# =========================================================

def generate_report(
    *,
    analysis_dir: Path,
    out_file: Path,
    experiment_name: str,
    ontology_version: str,
    prompt_version: str,
    extraction_version: str,
    source_experiment: str,
    examples_per_category: int,
) -> None:
    category_summary = read_csv(analysis_dir / "experiment7_final_category_summary.csv")
    decision_summary = read_csv(analysis_dir / "experiment7_reviewer_decision_summary.csv")
    crosstab = read_csv(analysis_dir / "experiment7_category_decision_crosstab.csv")
    examples = read_csv(analysis_dir / "experiment7_representative_examples.csv")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="BodySmall",
        parent=styles["BodyText"],
        fontSize=10,
        leading=13,
        spaceAfter=6,
        alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        spaceBefore=10,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Subsection",
        parent=styles["Heading3"],
        spaceBefore=8,
        spaceAfter=4,
    ))

    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    story: list[Any] = []

    story.append(Paragraph("Experiment 7 Report: Semantic Failure Analysis", styles["Title"]))
    story.append(Spacer(1, 12))

    add_paragraph(
        story,
        (
            f"<b>Experiment:</b> {escape_text(experiment_name)}<br/>"
            f"<b>Source evaluation:</b> {escape_text(source_experiment)}<br/>"
            f"<b>Ontology:</b> {escape_text(ontology_version)}<br/>"
            f"<b>Prompt:</b> {escape_text(prompt_version)}<br/>"
            f"<b>Extractor:</b> {escape_text(extraction_version)}"
        ),
        styles,
    )

    add_section(story, "1. Objective", styles)
    add_paragraph(
        story,
        (
            "Experiment 7 characterizes the remaining unresolved entity failures produced by the frozen ontology "
            "extraction pipeline. Unlike earlier experiments, the purpose is not to improve the ontology or prompt. "
            "The purpose is to explain why unresolved concepts remain after calibration and frozen evaluation."
        ),
        styles,
    )

    add_section(story, "2. Method", styles)
    add_paragraph(
        story,
        (
            "The analysis begins with unresolved entity terms from the Experiment 6 hallucination summary. "
            "A review workbench assigns preliminary categories using normalization, ontology lookup, lexical similarity, "
            "and heuristic rules. The reviewed file separates semantic category from reviewer decision so that the analysis "
            "can distinguish what kind of failure occurred from what action should be taken in future ontology development."
        ),
        styles,
    )

    add_section(story, "3. Final Category Distribution", styles)
    story.append(build_category_table(category_summary))
    story.append(Spacer(1, 10))

    add_section(story, "4. Reviewer Decision Distribution", styles)
    story.append(build_decision_table(decision_summary))
    story.append(Spacer(1, 10))

    add_section(story, "5. Category × Decision Crosstab", styles)
    add_paragraph(
        story,
        (
            "This table shows how semantic failure categories map to reviewer actions. "
            "It helps separate ontology-alignment causes from future curation recommendations."
        ),
        styles,
    )
    story.append(build_crosstab_table(crosstab))

    story.append(PageBreak())

    add_section(story, "6. Representative Examples", styles)
    selected_examples = top_examples_by_category(examples, max_per_category=examples_per_category)
    story.append(build_examples_table(selected_examples))

    add_section(story, "7. Key Findings", styles)
    findings = derive_key_findings(category_summary)
    for finding in findings:
        add_paragraph(story, f"• {escape_text(finding)}", styles)

    add_section(story, "8. Interpretation", styles)
    add_paragraph(
        story,
        (
            "The Experiment 7 review indicates that the remaining unresolved entity space is dominated by semantic "
            "normalization, ontology-gap, and ontology-scope issues rather than pure relation-generation failure. "
            "This supports the conclusion that the frozen baseline has moved past initial extraction feasibility and "
            "that future gains are likely to come from improved semantic normalization, corpus-level concept induction, "
            "and clearer ontology boundary management."
        ),
        styles,
    )

    add_section(story, "9. Implications for Experiment 8", styles)
    add_paragraph(
        story,
        (
            "Experiment 8 should preserve the frozen evaluation ontology while testing whether corpus-level ontology "
            "induction can reduce normalization and ontology-gap errors by allowing concepts and relationships to emerge "
            "across multiple related patents. Concepts marked for future ontology consideration or corpus validation should "
            "be tracked, but not retroactively added to the frozen benchmark before model-comparison experiments."
        ),
        styles,
    )

    add_section(story, "10. Conclusion", styles)
    add_paragraph(
        story,
        (
            "Experiment 7 completes the post-calibration failure analysis phase. It provides a reproducible methodology "
            "for explaining ontology induction errors and establishes that many remaining failures are better understood "
            "as ontology alignment and scope issues than as unsupported hallucinations. This strengthens the dissertation "
            "by moving beyond aggregate metrics toward a semantic explanation of performance limitations."
        ),
        styles,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)


# =========================================================
# CLI
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a PDF report for Experiment 7 semantic failure analysis."
    )

    parser.add_argument(
        "--analysis-dir",
        required=True,
        help="Directory containing Experiment 7 analysis CSV outputs.",
    )

    parser.add_argument(
        "--out-file",
        required=True,
        help="Path to write Experiment 7 PDF report.",
    )

    parser.add_argument(
        "--experiment-name",
        default="Experiment 7: Semantic Failure Analysis",
    )

    parser.add_argument(
        "--source-experiment",
        default="Experiment 6: Frozen 50-patent evaluation",
    )

    parser.add_argument(
        "--ontology-version",
        default="gold_standard_v0_4",
    )

    parser.add_argument(
        "--prompt-version",
        default="v4_relation_guided",
    )

    parser.add_argument(
        "--extraction-version",
        default="ontology_extraction_v2",
    )

    parser.add_argument(
        "--examples-per-category",
        type=int,
        default=4,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    generate_report(
        analysis_dir=Path(args.analysis_dir),
        out_file=Path(args.out_file),
        experiment_name=args.experiment_name,
        ontology_version=args.ontology_version,
        prompt_version=args.prompt_version,
        extraction_version=args.extraction_version,
        source_experiment=args.source_experiment,
        examples_per_category=args.examples_per_category,
    )

    print(f"Wrote Experiment 7 report: {args.out_file}")


if __name__ == "__main__":
    main()
