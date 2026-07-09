#!/usr/bin/env python3
"""
experiment7_generate_entity_review.py

Generates a first-pass entity review workbench for Experiment 7.

Input:
  - gold_standard_v0_4/entities.csv
  - gold_standard_v0_4/normalization_dictionary.csv
  - gold_standard_v0_4/classes.yaml
  - Experiment 6 aggregate/hallucination_summary.csv

Output:
  - experiment7_entity_review.csv

This script does not make final ontology decisions. It only generates
review suggestions for unresolved entity terms.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


# =========================================================
# Optional dependencies
# =========================================================

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover
    fuzz = None
    process = None


# =========================================================
# Data models
# =========================================================

@dataclass(frozen=True)
class GoldEntity:
    entity_id: str
    preferred_name: str
    primary_class_id: str
    definition: str = ""


@dataclass(frozen=True)
class GoldClass:
    class_id: str
    name: str
    parent_id: str
    description: str = ""


@dataclass(frozen=True)
class ReviewCandidate:
    raw_entity: str
    frequency: int


# =========================================================
# Generic helpers
# =========================================================

def normalize_text(value: Any) -> str:
    """
    Normalize text for lexical matching.

    Examples:
      "QCM Sensor" -> "qcm sensor"
      "Low-KDielectric" -> "low k dielectric"
      "Critical_Dimension" -> "critical dimension"
    """
    if value is None:
        return ""

    text = str(value).strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


# =========================================================
# Gold standard loaders
# =========================================================

def load_gold_entities(gold_dir: Path) -> dict[str, GoldEntity]:
    rows = read_csv(gold_dir / "entities.csv")
    entities: dict[str, GoldEntity] = {}

    for row in rows:
        entity_id = row.get("entity_id", "").strip()
        if not entity_id:
            continue

        preferred_name = (
            row.get("preferred_name")
            or row.get("name")
            or ""
        ).strip()

        primary_class_id = (
            row.get("primary_class_id")
            or row.get("class_id")
            or ""
        ).strip()

        definition = row.get("definition", "").strip()

        entities[entity_id] = GoldEntity(
            entity_id=entity_id,
            preferred_name=preferred_name,
            primary_class_id=primary_class_id,
            definition=definition,
        )

    return entities


def load_normalization_dictionary(gold_dir: Path) -> dict[str, str]:
    """
    Returns normalized alias -> canonical_entity_id.
    Supports either:
      alias, canonical_entity_id
    or:
      raw_term, canonical_entity_id
    """
    path = gold_dir / "normalization_dictionary.csv"
    if not path.exists():
        return {}

    rows = read_csv(path)
    mapping: dict[str, str] = {}

    for row in rows:
        alias = (
            row.get("alias")
            or row.get("raw_term")
            or row.get("term")
            or ""
        ).strip()

        canonical_entity_id = (
            row.get("canonical_entity_id")
            or row.get("entity_id")
            or ""
        ).strip()

        if alias and canonical_entity_id:
            mapping[normalize_text(alias)] = canonical_entity_id

    return mapping


def load_gold_classes(gold_dir: Path) -> dict[str, GoldClass]:
    """
    Loads classes.yaml if available.

    If PyYAML is not installed or classes.yaml is missing, returns an empty dict.
    """
    path = gold_dir / "classes.yaml"

    if not path.exists() or yaml is None:
        return {}

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    classes: dict[str, GoldClass] = {}

    for item in data.get("classes", []):
        class_id = str(item.get("class_id", "")).strip()
        if not class_id:
            continue

        classes[class_id] = GoldClass(
            class_id=class_id,
            name=str(item.get("name", "")).strip(),
            parent_id=str(item.get("parent_id", "") or "").strip(),
            description=str(item.get("description", "")).strip(),
        )

    return classes


# =========================================================
# Hallucination summary loader
# =========================================================

def load_unresolved_entity_candidates(
    hallucination_summary_path: Path,
    min_frequency: int,
) -> list[ReviewCandidate]:
    """
    Reads hallucination_summary.csv and extracts unresolved entity-like rows.

    Expected columns:
      rollup_type,value,count

    We keep rollup_type values commonly produced by the aggregate script:
      - unresolved_entity_term
      - unmatched_entity_output
    """
    rows = read_csv(hallucination_summary_path)
    candidates: list[ReviewCandidate] = []

    allowed_rollup_types = {
        "unresolved_entity_term",
        "unmatched_entity_output",
    }

    for row in rows:
        rollup_type = row.get("rollup_type", "").strip()
        value = row.get("value", "").strip()
        count = safe_int(row.get("count", 0))

        if rollup_type not in allowed_rollup_types:
            continue

        if not value:
            continue

        if count < min_frequency:
            continue

        candidates.append(
            ReviewCandidate(
                raw_entity=value,
                frequency=count,
            )
        )

    # Deduplicate by normalized raw entity, preserving max frequency.
    by_key: dict[str, ReviewCandidate] = {}

    for cand in candidates:
        key = normalize_text(cand.raw_entity)
        existing = by_key.get(key)

        if existing is None or cand.frequency > existing.frequency:
            by_key[key] = cand

    return sorted(
        by_key.values(),
        key=lambda c: (-c.frequency, normalize_text(c.raw_entity)),
    )


# =========================================================
# CLI
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Experiment 7 first-pass entity review CSV."
    )

    parser.add_argument(
        "--gold-dir",
        required=True,
        help="Path to frozen gold standard directory, e.g. gold_standard_v0_4.",
    )

    parser.add_argument(
        "--hallucination-summary",
        required=True,
        help="Path to hallucination_summary.csv from Experiment 6 aggregate output.",
    )

    parser.add_argument(
        "--out-file",
        required=True,
        help="Path to write experiment7_entity_review.csv.",
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum unresolved term frequency to include in the review file.",
    )

    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=92.0,
        help="RapidFuzz token-sort similarity threshold for normalization suggestions.",
    )

    return parser.parse_args()

    # =========================================================
# Review heuristics
# =========================================================

CONFIDENCE_ORDER = {
    "High": 3,
    "Medium": 2,
    "Low": 1,
    "": 0,
}


GRANULARITY_KEYWORDS = {
    "layer",
    "surface",
    "region",
    "portion",
    "side",
    "film",
    "interface",
    "profile",
    "segment",
    "area",
    "zone",
    "feature",
}


BOUNDARY_KEYWORDS = {
    "controller",
    "processor",
    "computer",
    "firmware",
    "software",
    "memory",
    "database",
    "network",
    "algorithm",
    "module",
    "server",
    "user interface",
    "communication",
    "signal processing",
}


POSSIBLE_HALLUCINATION_KEYWORDS = {
    "framework",
    "strategy",
    "architecture",
    "scheme",
    "engine",
    "intelligence",
    "optimization",
    "adaptive",
    "smart",
    "advanced",
}


CLASS_HINTS = [
    ("wafer", "CLS_WAFER"),
    ("substrate", "CLS_SUBSTRATE"),
    ("die", "CLS_DIE"),
    ("layer", "CLS_LAYER"),
    ("film", "CLS_FILM"),
    ("pattern", "CLS_PATTERN"),
    ("mask", "CLS_PATTERN"),
    ("interconnect", "CLS_INTERCONNECT"),
    ("via", "CLS_INTERCONNECT"),
    ("metal", "CLS_METAL"),
    ("dielectric", "CLS_DIELECTRIC"),
    ("photoresist", "CLS_PHOTORESIST"),
    ("resist", "CLS_PHOTORESIST"),
    ("gas", "CLS_GAS"),
    ("chemical", "CLS_CHEMICAL"),
    ("liquid", "CLS_CHEMICAL"),
    ("defect", "CLS_DEFECT"),
    ("particle", "CLS_PARTICLE_DEFECT"),
    ("contamination", "CLS_CONTAMINATION_DEFECT"),
    ("overlay", "CLS_OVERLAY"),
    ("thickness", "CLS_THICKNESS"),
    ("critical dimension", "CLS_DIMENSION"),
    ("dimension", "CLS_DIMENSION"),
    ("uniformity", "CLS_UNIFORMITY"),
    ("roughness", "CLS_ROUGHNESS"),
    ("yield", "CLS_YIELD_METRIC"),
    ("temperature", "CLS_TEMPERATURE"),
    ("pressure", "CLS_PRESSURE"),
    ("flow", "CLS_FLOW_RATE"),
    ("dose", "CLS_DOSE"),
    ("rf power", "CLS_RF_POWER"),
    ("sensor", "CLS_SENSOR"),
    ("chamber", "CLS_CHAMBER"),
    ("tool", "CLS_EQUIPMENT"),
    ("apparatus", "CLS_EQUIPMENT"),
    ("equipment", "CLS_EQUIPMENT"),
    ("metrology", "CLS_METROLOGY_TOOL"),
    ("inspection", "CLS_INSPECTION_TOOL"),
    ("lithography", "CLS_LITHOGRAPHY"),
    ("photolithography", "CLS_LITHOGRAPHY"),
    ("deposition", "CLS_DEPOSITION"),
    ("etch", "CLS_ETCHING"),
    ("etching", "CLS_ETCHING"),
    ("cleaning", "CLS_CLEANING"),
    ("cmp", "CLS_PLANARIZATION"),
    ("polishing", "CLS_PLANARIZATION"),
]


@dataclass(frozen=True)
class EntitySuggestion:
    suggested_category: str
    confidence: str
    suggested_entity_id: str = ""
    suggested_entity_name: str = ""
    suggested_class_id: str = ""
    suggested_class_name: str = ""
    suggested_action: str = ""
    reason: str = ""
    similarity_score: float = 0.0


def build_entity_name_lookup(
    entities: dict[str, GoldEntity],
) -> dict[str, str]:
    """
    Returns normalized entity name/id -> entity_id.
    """
    lookup: dict[str, str] = {}

    for entity_id, entity in entities.items():
        lookup[normalize_text(entity_id)] = entity_id

        if entity.preferred_name:
            lookup[normalize_text(entity.preferred_name)] = entity_id

    return lookup


def build_entity_choices(
    entities: dict[str, GoldEntity],
) -> list[tuple[str, str]]:
    """
    Returns list of (normalized_name, entity_id) for fuzzy matching.
    """
    choices: list[tuple[str, str]] = []

    for entity_id, entity in entities.items():
        if entity.preferred_name:
            choices.append((normalize_text(entity.preferred_name), entity_id))

    return choices


def get_class_name(
    class_id: str,
    classes: dict[str, GoldClass],
) -> str:
    if not class_id:
        return ""

    gold_class = classes.get(class_id)
    return gold_class.name if gold_class else ""


def get_entity_name(
    entity_id: str,
    entities: dict[str, GoldEntity],
) -> str:
    entity = entities.get(entity_id)
    return entity.preferred_name if entity else ""


def infer_class_from_keywords(
    normalized_term: str,
    classes: dict[str, GoldClass],
) -> tuple[str, str]:
    """
    Infer a possible class from keyword hints.

    Returns:
      (class_id, class_name)
    """
    for keyword, class_id in CLASS_HINTS:
        if keyword in normalized_term:
            return class_id, get_class_name(class_id, classes)

    return "", ""


def contains_any_keyword(
    normalized_term: str,
    keywords: set[str],
) -> Optional[str]:
    for keyword in sorted(keywords, key=len, reverse=True):
        if keyword in normalized_term:
            return keyword

    return None


def fuzzy_match_entity(
    normalized_term: str,
    choices: list[tuple[str, str]],
    entities: dict[str, GoldEntity],
    threshold: float,
) -> tuple[str, str, float]:
    if process is None or fuzz is None:
        return "", "", 0.0

    best_entity_id = ""
    best_score = 0.0

    for choice_text, entity_id in choices:
        scores = [
            fuzz.token_sort_ratio(normalized_term, choice_text),
            fuzz.token_set_ratio(normalized_term, choice_text),
            fuzz.partial_ratio(normalized_term, choice_text),
        ]
        score = max(float(s) for s in scores)

        if score > best_score:
            best_score = score
            best_entity_id = entity_id

    if best_score < threshold:
        return "", "", best_score

    return best_entity_id, get_entity_name(best_entity_id, entities), best_score


def action_for_category(category: str) -> str:
    if category == "Normalization":
        return "Add alias to normalization dictionary"

    if category == "Existing Entity":
        return "Review why existing entity did not resolve"

    if category == "Granularity":
        return "Review hierarchy or map to existing broader/narrower entity"

    if category == "Boundary":
        return "Likely ignore for frozen ontology; document scope decision"

    if category == "Possible Hallucination":
        return "Review evidence; likely exclude unless supported"

    if category == "Needs Review":
        return "Review manually; classify as alias, ontology gap, boundary, granularity, or extraction error"

    return "Review"


def classify_entity_candidate(
    candidate: ReviewCandidate,
    *,
    entities: dict[str, GoldEntity],
    classes: dict[str, GoldClass],
    normalization_lookup: dict[str, str],
    entity_name_lookup: dict[str, str],
    entity_choices: list[tuple[str, str]],
    similarity_threshold: float,
) -> EntitySuggestion:
    raw = candidate.raw_entity
    norm = normalize_text(raw)

    # -----------------------------------------------------
    # Rule 1: exact normalization dictionary match
    # -----------------------------------------------------
    if norm in normalization_lookup:
        entity_id = normalization_lookup[norm]
        entity = entities.get(entity_id)

        return EntitySuggestion(
            suggested_category="Normalization",
            confidence="High",
            suggested_entity_id=entity_id,
            suggested_entity_name=entity.preferred_name if entity else "",
            suggested_class_id=entity.primary_class_id if entity else "",
            suggested_class_name=get_class_name(entity.primary_class_id, classes) if entity else "",
            suggested_action=action_for_category("Normalization"),
            reason=(
                "Exact normalized term already appears in normalization_dictionary.csv. "
                "If it still appears unresolved, check merge/output dictionary or scorer loading."
            ),
            similarity_score=100.0,
        )

    # -----------------------------------------------------
    # Rule 2: exact entity name/id match
    # -----------------------------------------------------
    if norm in entity_name_lookup:
        entity_id = entity_name_lookup[norm]
        entity = entities.get(entity_id)

        return EntitySuggestion(
            suggested_category="Existing Entity",
            confidence="High",
            suggested_entity_id=entity_id,
            suggested_entity_name=entity.preferred_name if entity else "",
            suggested_class_id=entity.primary_class_id if entity else "",
            suggested_class_name=get_class_name(entity.primary_class_id, classes) if entity else "",
            suggested_action=action_for_category("Existing Entity"),
            reason=(
                "Term exactly matches an existing ontology entity name or ID after normalization, "
                "but did not resolve during scoring."
            ),
            similarity_score=100.0,
        )

    # -----------------------------------------------------
    # Rule 3: fuzzy lexical match to existing entity
    # -----------------------------------------------------
    matched_entity_id, matched_entity_name, score = fuzzy_match_entity(
        normalized_term=norm,
        choices=entity_choices,
        entities=entities,
        threshold=similarity_threshold,
    )

    if matched_entity_id:
        entity = entities.get(matched_entity_id)

        return EntitySuggestion(
            suggested_category="Normalization",
            confidence="Medium",
            suggested_entity_id=matched_entity_id,
            suggested_entity_name=matched_entity_name,
            suggested_class_id=entity.primary_class_id if entity else "",
            suggested_class_name=get_class_name(entity.primary_class_id, classes) if entity else "",
            suggested_action=action_for_category("Normalization"),
            reason=(
                f"Term is lexically similar to existing entity '{matched_entity_name}' "
                f"with token-sort similarity {score:.1f}."
            ),
            similarity_score=score,
        )

    # -----------------------------------------------------
    # Rule 4: boundary / out-of-scope indicators
    # -----------------------------------------------------
    boundary_keyword = contains_any_keyword(norm, BOUNDARY_KEYWORDS)

    if boundary_keyword:
        suggested_class_id, suggested_class_name = infer_class_from_keywords(norm, classes)

        return EntitySuggestion(
            suggested_category="Boundary",
            confidence="Medium",
            suggested_class_id=suggested_class_id,
            suggested_class_name=suggested_class_name,
            suggested_action=action_for_category("Boundary"),
            reason=(
                f"Contains boundary/scope keyword '{boundary_keyword}', suggesting a "
                "software/control/computing concept that may be outside the frozen ontology scope."
            ),
            similarity_score=score,
        )

    # -----------------------------------------------------
    # Rule 5: possible hallucinated abstraction indicators
    # -----------------------------------------------------
    hallucination_keyword = contains_any_keyword(norm, POSSIBLE_HALLUCINATION_KEYWORDS)

    if hallucination_keyword:
        suggested_class_id, suggested_class_name = infer_class_from_keywords(norm, classes)

        return EntitySuggestion(
            suggested_category="Possible Hallucination",
            confidence="Low",
            suggested_class_id=suggested_class_id,
            suggested_class_name=suggested_class_name,
            suggested_action=action_for_category("Possible Hallucination"),
            reason=(
                f"Contains abstraction keyword '{hallucination_keyword}', which often indicates "
                "an LLM-generated abstraction or weakly grounded concept."
            ),
            similarity_score=score,
        )

    # -----------------------------------------------------
    # Rule 6: granularity indicators
    # -----------------------------------------------------
    granularity_keyword = contains_any_keyword(norm, GRANULARITY_KEYWORDS)

    if granularity_keyword:
        suggested_class_id, suggested_class_name = infer_class_from_keywords(norm, classes)

        return EntitySuggestion(
            suggested_category="Granularity",
            confidence="Medium",
            suggested_class_id=suggested_class_id,
            suggested_class_name=suggested_class_name,
            suggested_action=action_for_category("Granularity"),
            reason=(
                f"Contains granularity keyword '{granularity_keyword}', suggesting a finer-grained "
                "or broader/narrower version of an ontology concept."
            ),
            similarity_score=score,
        )

    # -----------------------------------------------------
    # Rule 7: fallback possible ontology gap
    # -----------------------------------------------------
    suggested_class_id, suggested_class_name = infer_class_from_keywords(norm, classes)

    return EntitySuggestion(
        suggested_category="Needs Review",
        confidence="Low",
        suggested_class_id=suggested_class_id,
        suggested_class_name=suggested_class_name,
        suggested_action=action_for_category("Needs Review"),
        reason=(
            "No exact normalization match, exact ontology match, high-confidence fuzzy match, "
            "boundary keyword, hallucination keyword, or granularity keyword was found."
        ),
        similarity_score=score,
    )

    # =========================================================
# Review row generation
# =========================================================

ENTITY_REVIEW_FIELDNAMES = [
    "review_id",
    "raw_entity",
    "normalized_entity",
    "frequency",
    "suggested_category",
    "confidence",
    "suggested_action",
    "suggested_entity_id",
    "suggested_entity_name",
    "suggested_class_id",
    "suggested_class_name",
    "similarity_score",
    "reason",
    "reviewer_decision",
    "reviewer_notes",
]


def confidence_rank(confidence: str) -> int:
    return CONFIDENCE_ORDER.get(confidence, 0)


def make_review_id(index: int) -> str:
    return f"REV_{index:06d}"


def build_entity_review_rows(
    candidates: list[ReviewCandidate],
    *,
    entities: dict[str, GoldEntity],
    classes: dict[str, GoldClass],
    normalization_lookup: dict[str, str],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    """
    Generate review rows for unresolved entity candidates.

    The output is deterministic:
      1. classify each candidate
      2. sort by frequency descending
      3. sort by confidence descending
      4. sort by category/action/entity name
      5. assign stable review IDs after sorting
    """
    entity_name_lookup = build_entity_name_lookup(entities)
    entity_choices = build_entity_choices(entities)

    intermediate_rows: list[dict[str, Any]] = []

    for candidate in candidates:
        suggestion = classify_entity_candidate(
            candidate,
            entities=entities,
            classes=classes,
            normalization_lookup=normalization_lookup,
            entity_name_lookup=entity_name_lookup,
            entity_choices=entity_choices,
            similarity_threshold=similarity_threshold,
        )

        normalized_entity = normalize_text(candidate.raw_entity)

        intermediate_rows.append({
            "raw_entity": candidate.raw_entity,
            "normalized_entity": normalized_entity,
            "frequency": candidate.frequency,
            "suggested_category": suggestion.suggested_category,
            "confidence": suggestion.confidence,
            "suggested_action": suggestion.suggested_action,
            "suggested_entity_id": suggestion.suggested_entity_id,
            "suggested_entity_name": suggestion.suggested_entity_name,
            "suggested_class_id": suggestion.suggested_class_id,
            "suggested_class_name": suggestion.suggested_class_name,
            "similarity_score": round(suggestion.similarity_score, 2),
            "reason": suggestion.reason,
            "reviewer_decision": "",
            "reviewer_notes": "",
        })

    intermediate_rows.sort(
        key=lambda row: (
            -safe_int(row.get("frequency", 0)),
            -confidence_rank(str(row.get("confidence", ""))),
            str(row.get("suggested_category", "")),
            str(row.get("suggested_action", "")),
            normalize_text(row.get("raw_entity", "")),
        )
    )

    review_rows: list[dict[str, Any]] = []

    for index, row in enumerate(intermediate_rows, start=1):
        review_rows.append({
            "review_id": make_review_id(index),
            **row,
        })

    return review_rows


def summarize_review_rows(
    review_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Build a simple category summary for logging and optional future use.
    """
    summary: dict[tuple[str, str], int] = {}

    for row in review_rows:
        key = (
            str(row.get("suggested_category", "")),
            str(row.get("confidence", "")),
        )
        summary[key] = summary.get(key, 0) + 1

    summary_rows = []

    for (category, confidence), count in sorted(
        summary.items(),
        key=lambda item: (
            item[0][0],
            -confidence_rank(item[0][1]),
        )
    ):
        summary_rows.append({
            "suggested_category": category,
            "confidence": confidence,
            "count": count,
        })

    return summary_rows


SUMMARY_FIELDNAMES = [
    "suggested_category",
    "confidence",
    "count",
]

# =========================================================
# Main
# =========================================================

def main() -> None:
    args = parse_args()

    gold_dir = Path(args.gold_dir)
    hallucination_summary_path = Path(args.hallucination_summary)
    out_file = Path(args.out_file)

    print("Experiment 7 Entity Review Generator")
    print("------------------------------------")
    print(f"Gold directory:          {gold_dir}")
    print(f"Hallucination summary:   {hallucination_summary_path}")
    print(f"Output file:             {out_file}")
    print(f"Minimum frequency:       {args.min_frequency}")
    print(f"Similarity threshold:    {args.similarity_threshold}")
    print()

    entities = load_gold_entities(gold_dir)
    normalization_lookup = load_normalization_dictionary(gold_dir)
    classes = load_gold_classes(gold_dir)

    print(f"Loaded entities:          {len(entities):,}")
    print(f"Loaded normalization rows: {len(normalization_lookup):,}")
    print(f"Loaded classes:           {len(classes):,}")

    if yaml is None:
        print("Warning: PyYAML is not installed. Class names may be blank.")

    if fuzz is None or process is None:
        print("Warning: rapidfuzz is not installed. Fuzzy matching will be disabled.")

    candidates = load_unresolved_entity_candidates(
        hallucination_summary_path=hallucination_summary_path,
        min_frequency=args.min_frequency,
    )

    print(f"Loaded review candidates: {len(candidates):,}")
    print()

    review_rows = build_entity_review_rows(
        candidates,
        entities=entities,
        classes=classes,
        normalization_lookup=normalization_lookup,
        similarity_threshold=float(args.similarity_threshold),
    )

    write_csv(
        out_file,
        review_rows,
        ENTITY_REVIEW_FIELDNAMES,
    )

    summary_rows = summarize_review_rows(review_rows)
    summary_file = out_file.with_name(out_file.stem + "_summary.csv")

    write_csv(
        summary_file,
        summary_rows,
        SUMMARY_FIELDNAMES,
    )

    print(f"Wrote entity review file: {out_file}")
    print(f"Wrote summary file:       {summary_file}")
    print()

    print("Suggested category summary:")
    for row in summary_rows:
        print(
            f"  {row['suggested_category']:<24} "
            f"{row['confidence']:<8} "
            f"{row['count']:>5}"
        )

    print()
    print("Next step:")
    print("  Open the review CSV and fill reviewer_decision / reviewer_notes.")
    print("  Suggested reviewer decisions:")
    print("    ADD_ALIAS")
    print("    ADD_ENTITY_FUTURE")
    print("    MAP_TO_EXISTING")
    print("    GRANULARITY_REVIEW")
    print("    OUT_OF_SCOPE")
    print("    HALLUCINATION")
    print("    EXTRACTION_ERROR")
    print("    UNSURE")


if __name__ == "__main__":
    main()