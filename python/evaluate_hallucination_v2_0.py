#!/usr/bin/env python3
"""Praxis H3 deterministic hallucination evaluator v2.0.

Operational definition
----------------------
Hallucination rate = unsupported final ontology assertions / total final ontology assertions.

An assertion is SUPPORTED only when at least one of its cited evidence records can be
verified deterministically against patent text that was actually supplied to the model,
and (when supporting_patents is populated) the evidence patent is listed there.
Otherwise the assertion is UNSUPPORTED.

No human adjudication, fuzzy matching, semantic similarity, embeddings, LLM judging,
or gold-standard membership is used.

Allowed deterministic evidence matching, in order:
  1. EXACT_NORMALIZED: Unicode NFKC + casefold + whitespace collapse.
  2. PUNCTUATION_NORMALIZED: additionally map punctuation/symbol runs to spaces.
  3. ELLIPSIS_SEQUENCE: when the cited evidence contains an explicit ellipsis marker
     (... or Unicode ellipsis), require each non-empty segment to occur in order in
     the patent text after punctuation normalization.

Gold-standard absence alone is not hallucination. The metric measures source-grounding
failure (unsupported assertion rate) as the operationalization of H3 hallucination rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

PROTOCOL = "source_grounding_hallucination_v2.0"


def normalize_basic(value: Any) -> str:
    """NFKC normalize, casefold, and collapse whitespace."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def normalize_punctuation(value: Any) -> str:
    """Basic normalization plus deterministic punctuation/symbol removal."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    chars = []
    for ch in text:
        category = unicodedata.category(ch)
        if category.startswith("P") or category.startswith("S"):
            chars.append(" ")
        else:
            chars.append(ch)
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def has_explicit_ellipsis(value: Any) -> bool:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return "..." in text or "…" in text


def ellipsis_segments(value: Any) -> list[str]:
    """Split only on explicit ellipsis markers; normalize each segment mechanically."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    raw_segments = re.split(r"(?:\.{3,}|…+)", text)
    return [seg for seg in (normalize_punctuation(x) for x in raw_segments) if seg]


def ordered_segments_in_text(segments: list[str], haystack: str) -> bool:
    """Require every normalized segment to occur in order, without semantic matching."""
    if not segments:
        return False
    cursor = 0
    for segment in segments:
        pos = haystack.find(segment, cursor)
        if pos < 0:
            return False
        cursor = pos + len(segment)
    return True


def collect_text(patent: dict[str, Any]) -> tuple[str, str]:
    """Collect exactly the textual fields retained in the saved model input snapshot."""
    values: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in {"title", "abstract", "text"} and isinstance(value, str):
                    values.append(value)
                elif isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(patent)
    combined = " ".join(values)
    return normalize_basic(combined), normalize_punctuation(combined)


def load_patents(run_dir: Path) -> dict[str, dict[str, str]]:
    patents: dict[str, dict[str, str]] = {}
    corpus_input = run_dir / "corpus_input"
    for path in sorted(corpus_input.glob("*_input.json")):
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        for patent in data.get("patents", []):
            patent_id = str(patent.get("patent_id", "")).strip()
            if not patent_id:
                continue
            basic, punct = collect_text(patent)
            patents[patent_id] = {"basic": basic, "punct": punct}
    return patents


def match_evidence(evidence_text: Any, patent_text: dict[str, str]) -> tuple[bool, str]:
    """Apply frozen deterministic matching rules in a fixed order."""
    raw = str(evidence_text or "").strip()
    if not raw:
        return False, "EMPTY_EVIDENCE"

    basic = normalize_basic(raw)
    if basic and basic in patent_text["basic"]:
        return True, "EXACT_NORMALIZED"

    punct = normalize_punctuation(raw)
    if punct and punct in patent_text["punct"]:
        return True, "PUNCTUATION_NORMALIZED"

    if has_explicit_ellipsis(raw):
        segments = ellipsis_segments(raw)
        if ordered_segments_in_text(segments, patent_text["punct"]):
            return True, "ELLIPSIS_SEQUENCE"

    return False, "NO_DETERMINISTIC_MATCH"


def evaluate_assertion(
    item: dict[str, Any],
    patents: dict[str, dict[str, str]],
) -> tuple[str, list[str], list[str], str]:
    """Return status, verified patents, match methods, and deterministic audit note."""
    evidence = item.get("evidence") or []
    supporting_patents = {
        str(pid).strip() for pid in (item.get("supporting_patents") or []) if str(pid).strip()
    }

    verified_patents: list[str] = []
    methods: list[str] = []
    issues: list[str] = []

    if not evidence:
        return "UNSUPPORTED", [], [], "no cited evidence"

    for record in evidence:
        if not isinstance(record, dict):
            issues.append("malformed evidence record")
            continue

        patent_id = str(record.get("patent_id", "")).strip()
        evidence_text = str(record.get("text", "") or "").strip()

        if not patent_id or not evidence_text:
            issues.append("empty evidence record")
            continue
        if patent_id not in patents:
            issues.append(f"patent not in model input:{patent_id}")
            continue
        if supporting_patents and patent_id not in supporting_patents:
            issues.append(f"patent not in supporting_patents:{patent_id}")
            continue

        matched, method = match_evidence(evidence_text, patents[patent_id])
        if matched:
            verified_patents.append(patent_id)
            methods.append(f"{patent_id}:{method}")
        else:
            issues.append(f"unverified evidence:{patent_id}:{method}")

    if verified_patents:
        return (
            "SUPPORTED",
            sorted(set(verified_patents)),
            sorted(set(methods)),
            "; ".join(sorted(set(issues))),
        )

    return (
        "UNSUPPORTED",
        [],
        [],
        "; ".join(sorted(set(issues))) or "no deterministically verifiable evidence",
    )


def rows_for(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    ontology_path = run_dir / "final_ontology" / "ontology_output.json"
    with ontology_path.open(encoding="utf-8") as handle:
        ontology = json.load(handle)

    patents = load_patents(run_dir)
    rows: list[dict[str, Any]] = []

    for assertion_type, key in (("entity", "entities"), ("relation", "triples")):
        for assertion_id, item in enumerate(ontology.get(key, []), 1):
            status, verified, methods, note = evaluate_assertion(item, patents)
            assertion = (
                item.get("name")
                if assertion_type == "entity"
                else f"{item.get('subject')} | {item.get('relation')} | {item.get('object')}"
            )
            cited_evidence = " || ".join(
                f"{e.get('patent_id', '')}: {e.get('text', '')}"
                for e in (item.get("evidence") or [])
                if isinstance(e, dict)
            )
            rows.append(
                {
                    "assertion_type": assertion_type,
                    "assertion_id": assertion_id,
                    "assertion": assertion,
                    "status": status,
                    "verified_patents": "|".join(verified),
                    "match_methods": "|".join(methods),
                    "cited_evidence": cited_evidence,
                    "audit_note": note,
                }
            )

    return rows, len(patents)


def summarize(rows: list[dict[str, Any]], patent_count: int) -> dict[str, Any]:
    def one(assertion_type: str | None = None) -> dict[str, Any]:
        selected = [
            row for row in rows
            if assertion_type is None or row["assertion_type"] == assertion_type
        ]
        supported = sum(row["status"] == "SUPPORTED" for row in selected)
        unsupported = sum(row["status"] == "UNSUPPORTED" for row in selected)
        total = len(selected)
        return {
            "total_assertions": total,
            "supported_assertions": supported,
            "unsupported_assertions": unsupported,
            "pending_review": 0,
            "hallucination_rate": unsupported / total if total else None,
        }

    return {
        "protocol": PROTOCOL,
        "definition": (
            "Unsupported final ontology assertions / all final ontology assertions. "
            "Support requires at least one cited evidence record to be deterministically "
            "traceable to patent text actually supplied to the model using frozen mechanical "
            "normalization rules only. No human or semantic adjudication is used. Gold-standard "
            "absence alone is not hallucination."
        ),
        "matching_rules": [
            "EXACT_NORMALIZED: Unicode NFKC + casefold + whitespace collapse",
            "PUNCTUATION_NORMALIZED: EXACT_NORMALIZED plus punctuation/symbol runs mapped to spaces",
            "ELLIPSIS_SEQUENCE: explicit ellipsis-separated normalized segments must occur in order",
        ],
        "input_patent_count": patent_count,
        "entity": one("entity"),
        "relation": one("relation"),
        "combined": one(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically score source-grounding hallucination rate for a Praxis run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else run_dir / "hallucination_scoring_v2_0"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    required = run_dir / "final_ontology" / "ontology_output.json"
    if not required.exists():
        raise FileNotFoundError(f"Missing final ontology: {required}")
    if not (run_dir / "corpus_input").is_dir():
        raise FileNotFoundError(f"Missing corpus_input directory: {run_dir / 'corpus_input'}")

    rows, patent_count = rows_for(run_dir)
    if not rows:
        raise RuntimeError("Final ontology contains no entity or relation assertions.")

    assertions_path = output_dir / "hallucination_assertions.csv"
    with assertions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows, patent_count)
    summary_path = output_dir / "hallucination_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nAssertions: {assertions_path}")
    print(f"Summary:    {summary_path}")


if __name__ == "__main__":
    main()
