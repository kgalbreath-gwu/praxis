#!/usr/bin/env python3
"""
score_ontology_output_v3.py

Scores an LLM-generated ontology extraction JSON against a gold standard ontology.

Expected gold standard files:
  - entities.csv
  - triples.csv
  - normalization_dictionary.csv

Optional gold standard files:
  - classes.yaml
  - relations.yaml

Expected LLM output JSON format:
{
  "entities": [
    {
      "name": "particle defect",
      "class_id": "CLS_PARTICLE_DEFECT",
      "evidence_text": "...",
      "source_doc": "..."
    }
  ],
  "triples": [
    {
      "subject": "particle contamination",
      "relation": "contributes_to",
      "object": "contamination defect",
      "evidence_text": "...",
      "source_doc": "..."
    }
  ]
}

Also accepts:
  - "relations" instead of "triples"
  - "preferred_name" instead of "name"
  - subject/object IDs or names
  - relation IDs or relation names

Outputs:
  - scoring_summary.json
  - relation_metrics.csv
  - entity_matches.csv
  - triple_matches.csv
  - gold_unmatched_predictions.csv

Usage:
  python score_ontology_output.py \
    --gold-dir ./gold_standard_v0_1 \
    --llm-output ./outputs/model_output.json \
    --out-dir ./score_results
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# -----------------------------
# Utility functions
# -----------------------------

def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_text(value: Any) -> str:
    """Basic lexical normalization for matching."""
    if value is None:
        return ""
    s = str(value).strip()
    s = s.replace("_", " ")
    s = s.replace("-", " ")
    # Split CamelCase: ParticleDefect -> Particle Defect
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def safe_div(num: float, den: float) -> float:
    return 0.0 if den == 0 else num / den


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


# -----------------------------
# Data models
# -----------------------------

@dataclass(frozen=True)
class GoldEntity:
    entity_id: str
    preferred_name: str
    class_id: str


@dataclass(frozen=True)
class GoldTriple:
    triple_id: str
    subject_id: str
    relation_id: str
    object_id: str


# -----------------------------
# Gold standard loading
# -----------------------------

def load_gold_entities(gold_dir: Path) -> Dict[str, GoldEntity]:
    rows = read_csv(gold_dir / "entities.csv")
    entities: Dict[str, GoldEntity] = {}
    for row in rows:
        eid = row.get("entity_id", "").strip()
        name = row.get("preferred_name", row.get("name", "")).strip()
        cid = row.get("primary_class_id", row.get("class_id", "")).strip()
        if eid:
            entities[eid] = GoldEntity(entity_id=eid, preferred_name=name, class_id=cid)
    return entities


def load_gold_triples(gold_dir: Path) -> Dict[str, GoldTriple]:
    rows = read_csv(gold_dir / "triples.csv")
    triples: Dict[str, GoldTriple] = {}
    for row in rows:
        tid = row.get("triple_id", "").strip()
        sid = row.get("subject_id", row.get("subject_entity_id", "")).strip()
        rid = row.get("relation_id", "").strip()
        oid = row.get("object_id", row.get("object_entity_id", "")).strip()
        if tid:
            triples[tid] = GoldTriple(triple_id=tid, subject_id=sid, relation_id=rid, object_id=oid)
    return triples


def load_normalization_dictionary(gold_dir: Path) -> Dict[str, str]:
    """
    Returns normalized raw term -> canonical entity_id.
    Supports common column names:
      raw_term, canonical_entity_id
      raw_term, entity_id
    """
    path = gold_dir / "normalization_dictionary.csv"
    if not path.exists():
        return {}
    rows = read_csv(path)
    mapping: Dict[str, str] = {}
    for row in rows:
        raw = row.get("raw_term", row.get("alias", row.get("term", ""))).strip()
        eid = row.get("canonical_entity_id", row.get("entity_id", "")).strip()
        if raw and eid:
            mapping[normalize_text(raw)] = eid
    return mapping


def load_relation_lookup(gold_dir: Path) -> Dict[str, str]:
    """
    Minimal relation-name normalization. Uses relations.yaml if PyYAML is available.
    Always includes relation IDs and common normalized relation names.
    """
    lookup: Dict[str, str] = {}

    # Known relation names from the current ontology.
    known = {
        "REL_IS_A": "is_a",
        "REL_PART_OF": "part_of",
        "REL_OCCURS_DURING": "occurs_during",
        "REL_USES": "uses",
        "REL_PRODUCES": "produces",
        "REL_REMOVES": "removes",
        "REL_CAUSED_BY": "caused_by",
        "REL_CONTRIBUTES_TO": "contributes_to",
        "REL_AFFECTS": "affects",
        "REL_RESULTS_IN": "results_in",
        "REL_MITIGATED_BY": "mitigated_by",
        "REL_MEASURED_BY": "measured_by",
        "REL_HAS_MEASUREMENT": "has_measurement",
        "REL_HAS_CHARACTERISTIC": "has_characteristic",
        "REL_HAS_PARAMETER": "has_parameter",
        "REL_HAS_UNIT": "has_unit",
        "REL_CONTROLS": "controls",
        "REL_REPORTS": "reports",
        "REL_MONITORS": "monitors",
        "REL_TRIGGERS": "triggers",
        "REL_LOCATED_IN": "located_in",
    }

    for rid, name in known.items():
        lookup[normalize_text(rid)] = rid
        lookup[normalize_text(name)] = rid

    # Optional YAML parse
    yml = gold_dir / "relations.yaml"
    if yml.exists():
        try:
            import yaml  # type: ignore
            data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
            for rel in data.get("relations", []):
                rid = str(rel.get("relation_id", "")).strip()
                name = str(rel.get("name", "")).strip()
                if rid:
                    lookup[normalize_text(rid)] = rid
                if rid and name:
                    lookup[normalize_text(name)] = rid
        except Exception:
            pass

    return lookup


def build_entity_lookup(
    entities: Dict[str, GoldEntity],
    norm_dict: Dict[str, str],
) -> Dict[str, str]:
    """
    Build normalized term -> entity_id lookup from:
      - entity IDs
      - preferred names
      - normalized dictionary
    """
    lookup: Dict[str, str] = {}
    for eid, ent in entities.items():
        lookup[normalize_text(eid)] = eid
        lookup[normalize_text(ent.preferred_name)] = eid

        # Add lower/camel/spacing variant automatically.
        spaced = normalize_text(ent.preferred_name)
        if spaced:
            lookup[spaced] = eid

    lookup.update(norm_dict)
    return lookup


# -----------------------------
# LLM output parsing
# -----------------------------

def load_llm_output(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing LLM output file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("LLM output JSON must be an object at the top level.")
    return data


def get_llm_entities(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = data.get("entities", [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("LLM output field 'entities' must be a list.")
    return [x for x in raw if isinstance(x, dict)]


def get_llm_triples(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = data.get("triples", data.get("relations", []))
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("LLM output field 'triples' or 'relations' must be a list.")
    return [x for x in raw if isinstance(x, dict)]


def resolve_entity(value: Any, entity_lookup: Dict[str, str]) -> Optional[str]:
    key = normalize_text(value)
    return entity_lookup.get(key)


def resolve_relation(value: Any, relation_lookup: Dict[str, str]) -> Optional[str]:
    key = normalize_text(value)
    return relation_lookup.get(key)


# -----------------------------
# Scoring
# -----------------------------

def score_entities(
    llm_entities: List[Dict[str, Any]],
    gold_entities: Dict[str, GoldEntity],
    entity_lookup: Dict[str, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Set[str], Set[str]]:
    gold_ids = set(gold_entities.keys())
    predicted_ids: Set[str] = set()
    unresolved_terms: Set[str] = set()
    rows: List[Dict[str, Any]] = []

    for i, ent in enumerate(llm_entities, start=1):
        raw_name = (
            ent.get("entity_id")
            or ent.get("id")
            or ent.get("preferred_name")
            or ent.get("name")
            or ent.get("term")
        )

        normalized_raw = normalize_text(raw_name)
        resolved = resolve_entity(raw_name, entity_lookup)
        matched = resolved in gold_ids if resolved else False

        if resolved:
            predicted_ids.add(resolved)
        elif normalized_raw:
            unresolved_terms.add(normalized_raw)

        rows.append({
            "llm_row": i,
            "raw_entity": raw_name,
            "normalized_raw_entity": normalized_raw,
            "predicted_class_id": ent.get("class_id", ent.get("primary_class_id", "")),
            "matched": matched,
            "matched_entity_id": resolved or "",
            "matched_preferred_name": gold_entities[resolved].preferred_name if matched and resolved else "",
            "evidence_text": ent.get("evidence_text", ""),
            "source_doc": ent.get("source_doc", ""),
        })

    tp = len(predicted_ids & gold_ids)
    fp = len(predicted_ids - gold_ids) + len(unresolved_terms)
    fn = len(gold_ids - predicted_ids)

    metrics = {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        **prf(tp, fp, fn),
        "gold_entity_count": len(gold_ids),
        "predicted_entity_count": len(llm_entities),
        "unique_resolved_predicted_entity_count": len(predicted_ids),
        "unique_unresolved_entity_count": len(unresolved_terms),
        "unique_matched_entity_count": len(predicted_ids & gold_ids),
    }

    return metrics, rows, predicted_ids, gold_ids


def compute_relation_metrics(
    gold_set: Set[Tuple[str, str, str]],
    predicted_set: Set[Tuple[str, str, str]],
    relation_ids: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Compute one-vs-rest exact-match metrics per gold relation type and macro averages.

    Macro averaging is over relation types represented in the frozen gold standard.
    Relations predicted outside the gold vocabulary are handled as global false positives
    but are not added as new macro-average classes.
    """
    rows: List[Dict[str, Any]] = []
    for rid in sorted(relation_ids):
        g = {t for t in gold_set if t[1] == rid}
        p = {t for t in predicted_set if t[1] == rid}
        tp = len(g & p)
        fp = len(p - g)
        fn = len(g - p)
        metrics = prf(tp, fp, fn)
        rows.append({
            "relation_id": rid,
            "gold_count": len(g),
            "predicted_count": len(p),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            **metrics,
        })

    if rows:
        macro = {
            "macro_precision": round(sum(r["precision"] for r in rows) / len(rows), 6),
            "macro_recall": round(sum(r["recall"] for r in rows) / len(rows), 6),
            "macro_f1": round(sum(r["f1"] for r in rows) / len(rows), 6),
            "relation_type_count": len(rows),
        }
    else:
        macro = {"macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0, "relation_type_count": 0}
    return rows, macro


def score_triples(
    llm_triples: List[Dict[str, Any]],
    gold_triples: Dict[str, GoldTriple],
    entity_lookup: Dict[str, str],
    relation_lookup: Dict[str, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    gold_set: Set[Tuple[str, str, str]] = {
        (t.subject_id, t.relation_id, t.object_id) for t in gold_triples.values()
    }

    predicted_set: Set[Tuple[str, str, str]] = set()
    rows: List[Dict[str, Any]] = []
    gold_unmatched_predictions: List[Dict[str, Any]] = []

    for i, tri in enumerate(llm_triples, start=1):
        raw_subject = tri.get("subject_id", tri.get("subject", tri.get("source", "")))
        raw_relation = tri.get("relation_id", tri.get("relation", tri.get("predicate", "")))
        raw_object = tri.get("object_id", tri.get("object", tri.get("target", "")))

        sid = resolve_entity(raw_subject, entity_lookup)
        rid = resolve_relation(raw_relation, relation_lookup)
        oid = resolve_entity(raw_object, entity_lookup)

        resolved_complete = bool(sid and rid and oid)
        triple_key = (sid or "", rid or "", oid or "")
        matched = resolved_complete and triple_key in gold_set

        if resolved_complete:
            predicted_set.add(triple_key)

        row = {
            "llm_row": i,
            "raw_subject": raw_subject,
            "raw_relation": raw_relation,
            "raw_object": raw_object,
            "resolved_subject_id": sid or "",
            "resolved_relation_id": rid or "",
            "resolved_object_id": oid or "",
            "resolved_complete": resolved_complete,
            "matched": matched,
            "evidence_text": tri.get("evidence_text", ""),
            "source_doc": tri.get("source_doc", ""),
        }
        rows.append(row)

        if not matched:
            mismatch_type = (
                "unresolved_reference"
                if not resolved_complete
                else "resolved_but_not_in_gold"
            )

            gold_unmatched_predictions.append(
                {
                    **row,
                    "mismatch_type": mismatch_type,
                }
            )

    tp = len(predicted_set & gold_set)
    fp = len(predicted_set - gold_set) + sum(1 for r in rows if not r["resolved_complete"])
    fn = len(gold_set - predicted_set)

    metrics = {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        **prf(tp, fp, fn),
        "gold_triple_count": len(gold_set),
        "predicted_triple_count": len(llm_triples),
        "unique_resolved_predicted_triple_count": len(predicted_set),
        "gold_unmatched_count": len(
            gold_unmatched_predictions
        ),
        "gold_unmatched_rate": round(
            safe_div(
                len(gold_unmatched_predictions),
                len(llm_triples),
            ),
            6,
        ),
    }

    relation_ids = {t.relation_id for t in gold_triples.values()}
    relation_rows, relation_macro = compute_relation_metrics(gold_set, predicted_set, relation_ids)
    metrics.update(relation_macro)

    return metrics, rows, gold_unmatched_predictions, relation_rows


def run_score(gold_dir: Path, llm_output: Path, out_dir: Path, ontology_version: str) -> Dict[str, Any]:
    gold_entities = load_gold_entities(gold_dir)
    gold_triples = load_gold_triples(gold_dir)
    norm_dict = load_normalization_dictionary(gold_dir)
    relation_lookup = load_relation_lookup(gold_dir)
    entity_lookup = build_entity_lookup(gold_entities, norm_dict)

    llm_data = load_llm_output(llm_output)
    llm_entities = get_llm_entities(llm_data)
    llm_triples = get_llm_triples(llm_data)

    entity_metrics, entity_rows, _, _ = score_entities(llm_entities, gold_entities, entity_lookup)
    (
        triple_metrics,
        triple_rows,
        gold_unmatched_rows,
        relation_metric_rows,
    ) = score_triples(
        llm_triples,
        gold_triples,
        entity_lookup,
        relation_lookup,
    )

    summary = {
        "gold_dir": str(gold_dir),
        "ontology_version": ontology_version,
        "llm_output": str(llm_output),
        "entity_metrics": entity_metrics,
        "triple_metrics": triple_metrics,
        "overall": {
            "macro_f1_entity_triple": round(
                (
                    entity_metrics["f1"]
                    + triple_metrics["f1"]
                )
                / 2,
                6,
            ),
            "entity_f1": entity_metrics["f1"],
            "triple_f1_micro": triple_metrics["f1"],
            "relation_f1_macro": triple_metrics["macro_f1"],
            "triple_gold_unmatched_rate": (
                triple_metrics["gold_unmatched_rate"]
            ),
        },
        "notes": [
            (
                "Entity and relation F1 use exact normalized canonical matching; partial/hierarchical matches are not assigned arbitrary fractional credit."
            ),
            (
                "Relation macro F1 is the unweighted mean of per-relation F1 across relation types represented in the frozen gold standard."
            ),
            (
                "A gold-unmatched prediction is a predicted triple that does not match the current gold standard after permitted normalization."
            ),
            (
                "Gold-standard mismatch does not establish that a prediction lacks support in the source corpus."
            ),
            (
                "Source-supported novel concepts require separate manual or LLM-judge review."
            ),
            (
                "Provenance integrity and hallucination are evaluated separately from this scorer."
            ),
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "scoring_summary.json", summary)

    write_csv(
        out_dir / "relation_metrics.csv",
        relation_metric_rows,
        [
            "relation_id", "gold_count", "predicted_count",
            "true_positive", "false_positive", "false_negative",
            "precision", "recall", "f1",
        ],
    )

    write_csv(
        out_dir / "entity_matches.csv",
        entity_rows,
        [
            "llm_row",
            "raw_entity",
            "normalized_raw_entity",
            "predicted_class_id",
            "matched",
            "matched_entity_id",
            "matched_preferred_name",
            "evidence_text",
            "source_doc",
        ],
    )

    write_csv(
        out_dir / "triple_matches.csv",
        triple_rows,
        [
            "llm_row",
            "raw_subject",
            "raw_relation",
            "raw_object",
            "resolved_subject_id",
            "resolved_relation_id",
            "resolved_object_id",
            "resolved_complete",
            "matched",
            "evidence_text",
            "source_doc",
        ],
    )

    write_csv(
        out_dir / "gold_unmatched_predictions.csv",
        gold_unmatched_rows,
        [
            "llm_row",
            "mismatch_type",
            "raw_subject",
            "raw_relation",
            "raw_object",
            "resolved_subject_id",
            "resolved_relation_id",
            "resolved_object_id",
            "resolved_complete",
            "matched",
            "evidence_text",
            "source_doc",
        ],
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an LLM ontology output against a gold standard.")
    parser.add_argument("--gold-dir", required=True, help="Directory containing gold standard CSV/YAML files.")
    parser.add_argument("--llm-output", required=True, help="Path to LLM output JSON.")
    parser.add_argument("--out-dir", required=True, help="Directory to write scoring results.")
    parser.add_argument("--ontology-version", required=True, help="Version of the ontology to use.")
    args = parser.parse_args()

    summary = run_score(
        gold_dir=Path(args.gold_dir),
        ontology_version=args.ontology_version,
        llm_output=Path(args.llm_output),
        out_dir=Path(args.out_dir),
    )

    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
