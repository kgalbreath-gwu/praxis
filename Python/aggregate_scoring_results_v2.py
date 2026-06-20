#!/usr/bin/env python3
"""
aggregate_scoring_results_v2.py

Aggregates ontology scoring outputs across single-patent runs.

Expected run structure:
  experiment_root/<run_label>/scoring/{scoring_summary.json,entity_matches.csv,triple_matches.csv,hallucinations.csv}

Outputs:
  aggregate_summary.json
  aggregate_metrics.csv
  run_metrics.csv
  hallucination_rollup.csv
  hallucination_summary.csv
  entity_frequency_rollup.csv
  relation_frequency_rollup.csv
  unmatched_gold_entities.csv
  unmatched_gold_triples.csv

Usage:
  python aggregate_scoring_results_v2.py \
    --experiment-root /home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents \
    --gold-dir /home/kevin/gx10_share/praxis/gold_standard_v0_1 \
    --out-dir /home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents/aggregate
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 6),
        "median": round(statistics.median(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
    }


def load_gold_entities(gold_dir: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for row in read_csv(gold_dir / "entities.csv"):
        entity_id = row.get("entity_id", "").strip()
        if entity_id:
            out[entity_id] = {
                "entity_id": entity_id,
                "preferred_name": row.get("preferred_name", row.get("name", "")),
                "primary_class_id": row.get("primary_class_id", row.get("class_id", "")),
                "curation_status": row.get("curation_status", ""),
            }
    return out


def load_gold_triples(gold_dir: Path) -> Dict[Tuple[str, str, str], Dict[str, str]]:
    out: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for row in read_csv(gold_dir / "triples.csv"):
        sid = row.get("subject_id", row.get("subject_entity_id", "")).strip()
        rid = row.get("relation_id", "").strip()
        oid = row.get("object_id", row.get("object_entity_id", "")).strip()
        if sid and rid and oid:
            out[(sid, rid, oid)] = {
                "triple_id": row.get("triple_id", ""),
                "subject_id": sid,
                "relation_id": rid,
                "object_id": oid,
                "curation_status": row.get("curation_status", ""),
                "notes": row.get("notes", ""),
            }
    return out


def discover_scoring_summaries(experiment_root: Path) -> List[Path]:
    return sorted(experiment_root.glob("*/scoring/scoring_summary.json"))


def infer_patent_id(run_dir: Path, summary: Dict[str, Any]) -> str:
    llm_output = summary.get("llm_output", "")
    if llm_output:
        try:
            normalized_schema = Path(llm_output).parent / "normalized_schema.json"
            if normalized_schema.exists():
                payload = read_json(normalized_schema)
                if payload.get("patent_id"):
                    return str(payload["patent_id"])
        except Exception:
            pass
    return run_dir.name.split("_")[0]


def is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def aggregate(experiment_root: Path, gold_dir: Path, out_dir: Path, ontology_version: str) -> Dict[str, Any]:
    gold_entities = load_gold_entities(gold_dir)
    gold_triples = load_gold_triples(gold_dir)
    scoring_paths = discover_scoring_summaries(experiment_root)

    run_rows: List[Dict[str, Any]] = []
    hallucination_rows: List[Dict[str, Any]] = []
    triple_match_rows: List[Dict[str, Any]] = []

    matched_entity_counter: Counter[str] = Counter()
    matched_triple_counter: Counter[Tuple[str, str, str]] = Counter()
    matched_relation_counter: Counter[str] = Counter()
    unresolved_entity_counter: Counter[str] = Counter()

    gold_entity_seen_in_runs: Dict[str, set[str]] = defaultdict(set)
    gold_triple_seen_in_runs: Dict[Tuple[str, str, str], set[str]] = defaultdict(set)

    hallucination_type_counter: Counter[str] = Counter()
    hallucinated_entity_counter: Counter[str] = Counter()
    hallucinated_relation_counter: Counter[str] = Counter()
    hallucinated_subject_counter: Counter[str] = Counter()
    hallucinated_object_counter: Counter[str] = Counter()

    for scoring_path in scoring_paths:
        run_dir = scoring_path.parent.parent
        scoring_dir = scoring_path.parent
        summary = read_json(scoring_path)
        patent_id = infer_patent_id(run_dir, summary)

        entity = summary.get("entity_metrics", {})
        triple = summary.get("triple_metrics", {})
        overall = summary.get("overall", {})

        run_rows.append({
            "run_label": run_dir.name,
            "ontology_version": ontology_version,
            "patent_id": patent_id,
            "llm_output": summary.get("llm_output", ""),
            "entity_precision": entity.get("precision", 0),
            "entity_recall": entity.get("recall", 0),
            "entity_f1": entity.get("f1", 0),
            "entity_tp": entity.get("true_positive", 0),
            "entity_fp": entity.get("false_positive", 0),
            "entity_fn": entity.get("false_negative", 0),
            "gold_entity_count": entity.get("gold_entity_count", 0),
            "predicted_entity_count": entity.get("predicted_entity_count", 0),
            "unique_resolved_predicted_entity_count": entity.get("unique_resolved_predicted_entity_count", ""),
            "unique_unresolved_entity_count": entity.get("unique_unresolved_entity_count", ""),
            "triple_precision": triple.get("precision", 0),
            "triple_recall": triple.get("recall", 0),
            "triple_f1": triple.get("f1", 0),
            "triple_tp": triple.get("true_positive", 0),
            "triple_fp": triple.get("false_positive", 0),
            "triple_fn": triple.get("false_negative", 0),
            "gold_triple_count": triple.get("gold_triple_count", 0),
            "predicted_triple_count": triple.get("predicted_triple_count", 0),
            "unique_resolved_predicted_triple_count": triple.get("unique_resolved_predicted_triple_count", ""),
            "hallucination_count": triple.get("hallucination_count", 0),
            "hallucination_rate": triple.get("hallucination_rate", 0),
            "macro_f1_entity_triple": overall.get("macro_f1_entity_triple", 0),
        })

        for row in read_csv(scoring_dir / "entity_matches.csv"):
            matched_entity_id = row.get("matched_entity_id", "").strip()
            raw_entity = row.get("raw_entity", "").strip()
            normalized_raw = row.get("normalized_raw_entity", "").strip()

            if is_true(row.get("matched")) and matched_entity_id:
                matched_entity_counter[matched_entity_id] += 1
                gold_entity_seen_in_runs[matched_entity_id].add(run_dir.name)
            elif raw_entity:
                unresolved_entity_counter[normalized_raw or raw_entity] += 1

        for row in read_csv(scoring_dir / "triple_matches.csv"):
            sid = row.get("resolved_subject_id", "").strip()
            rid = row.get("resolved_relation_id", "").strip()
            oid = row.get("resolved_object_id", "").strip()

            raw_subject = row.get("raw_subject", "").strip()
            raw_relation = row.get("raw_relation", "").strip()
            raw_object = row.get("raw_object", "").strip()

            resolved_complete = is_true(row.get("resolved_complete"))
            matched = is_true(row.get("matched"))

            # Add every row to aggregate triple match rollup
            triple_match_rows.append({
                "run_label": run_dir.name,
                "patent_id": patent_id,
                "llm_row": row.get("llm_row", ""),
                "raw_subject": raw_subject,
                "raw_relation": raw_relation,
                "raw_object": raw_object,
                "resolved_subject_id": sid,
                "resolved_relation_id": rid,
                "resolved_object_id": oid,
                "resolved_complete": resolved_complete,
                "matched": matched,
                "failure_reason": (
                    "matched"
                    if matched
                    else "unresolved_subject"
                    if not sid
                    else "unresolved_relation"
                    if not rid
                    else "unresolved_object"
                    if not oid
                    else "resolved_but_not_in_gold"
                ),
                "evidence_text": row.get("evidence_text", ""),
                "source_doc": row.get("source_doc", ""),
            })

            if matched and sid and rid and oid:
                key = (sid, rid, oid)
                matched_triple_counter[key] += 1
                matched_relation_counter[rid] += 1
                gold_triple_seen_in_runs[key].add(run_dir.name)

        for row in read_csv(scoring_dir / "hallucinations.csv"):
            htype = row.get("hallucination_type", "").strip()
            raw_subject = row.get("raw_subject", "").strip()
            raw_relation = row.get("raw_relation", "").strip()
            raw_object = row.get("raw_object", "").strip()

            hallucination_type_counter[htype] += 1
            hallucinated_relation_counter[raw_relation] += 1
            hallucinated_subject_counter[raw_subject] += 1
            hallucinated_object_counter[raw_object] += 1

            if not row.get("resolved_subject_id", "").strip() and raw_subject:
                hallucinated_entity_counter[raw_subject] += 1
            if not row.get("resolved_object_id", "").strip() and raw_object:
                hallucinated_entity_counter[raw_object] += 1

            hallucination_rows.append({
                "run_label": run_dir.name,
                "patent_id": patent_id,
                "hallucination_type": htype,
                "raw_subject": raw_subject,
                "raw_relation": raw_relation,
                "raw_object": raw_object,
                "resolved_subject_id": row.get("resolved_subject_id", ""),
                "resolved_relation_id": row.get("resolved_relation_id", ""),
                "resolved_object_id": row.get("resolved_object_id", ""),
                "resolved_complete": row.get("resolved_complete", ""),
                "matched": row.get("matched", ""),
                "evidence_text": row.get("evidence_text", ""),
                "source_doc": row.get("source_doc", ""),
            })

    metric_fields = [
        "entity_precision", "entity_recall", "entity_f1",
        "triple_precision", "triple_recall", "triple_f1",
        "hallucination_rate", "macro_f1_entity_triple",
        "predicted_entity_count", "predicted_triple_count", "hallucination_count",
    ]

    aggregate_metrics = {
        field: summarize([safe_float(row.get(field)) for row in run_rows])
        for field in metric_fields
    }

    totals = {
        "runs_scored": len(run_rows),
        "total_entity_tp": sum(safe_int(row.get("entity_tp")) for row in run_rows),
        "total_entity_fp": sum(safe_int(row.get("entity_fp")) for row in run_rows),
        "total_entity_fn": sum(safe_int(row.get("entity_fn")) for row in run_rows),
        "total_triple_tp": sum(safe_int(row.get("triple_tp")) for row in run_rows),
        "total_triple_fp": sum(safe_int(row.get("triple_fp")) for row in run_rows),
        "total_triple_fn": sum(safe_int(row.get("triple_fn")) for row in run_rows),
        "total_hallucinations": sum(safe_int(row.get("hallucination_count")) for row in run_rows),
    }

    entity_frequency_rows = []
    for entity_id, count in matched_entity_counter.most_common():
        gold = gold_entities.get(entity_id, {})
        entity_frequency_rows.append({
            "entity_id": entity_id,
            "preferred_name": gold.get("preferred_name", ""),
            "primary_class_id": gold.get("primary_class_id", ""),
            "match_count": count,
            "run_count": len(gold_entity_seen_in_runs.get(entity_id, set())),
        })

    relation_frequency_rows = []
    for triple_key, count in matched_triple_counter.most_common():
        sid, rid, oid = triple_key
        relation_frequency_rows.append({
            "subject_id": sid,
            "subject_name": gold_entities.get(sid, {}).get("preferred_name", sid),
            "relation_id": rid,
            "object_id": oid,
            "object_name": gold_entities.get(oid, {}).get("preferred_name", oid),
            "match_count": count,
            "run_count": len(gold_triple_seen_in_runs.get(triple_key, set())),
        })

    unmatched_gold_entity_rows = []
    for entity_id, gold in gold_entities.items():
        if matched_entity_counter.get(entity_id, 0) == 0:
            unmatched_gold_entity_rows.append({
                "entity_id": entity_id,
                "preferred_name": gold.get("preferred_name", ""),
                "primary_class_id": gold.get("primary_class_id", ""),
                "curation_status": gold.get("curation_status", ""),
                "matched_count": 0,
                "runs_scored": len(run_rows),
            })

    write_csv(out_dir / "triple_matches_rollup.csv", triple_match_rows, [
        "run_label",
        "patent_id",
        "llm_row",
        "raw_subject",
        "raw_relation",
        "raw_object",
        "resolved_subject_id",
        "resolved_relation_id",
        "resolved_object_id",
        "resolved_complete",
        "matched",
        "failure_reason",
        "evidence_text",
        "source_doc",
    ])
    
    unmatched_gold_triple_rows = []
    for key, gold in gold_triples.items():
        if matched_triple_counter.get(key, 0) == 0:
            sid, rid, oid = key
            unmatched_gold_triple_rows.append({
                "triple_id": gold.get("triple_id", ""),
                "subject_id": sid,
                "subject_name": gold_entities.get(sid, {}).get("preferred_name", sid),
                "relation_id": rid,
                "object_id": oid,
                "object_name": gold_entities.get(oid, {}).get("preferred_name", oid),
                "curation_status": gold.get("curation_status", ""),
                "notes": gold.get("notes", ""),
                "matched_count": 0,
                "runs_scored": len(run_rows),
            })

    hallucination_summary_rows = []
    for term, count in hallucinated_entity_counter.most_common(100):
        hallucination_summary_rows.append({"rollup_type": "unresolved_entity_term", "value": term, "count": count})
    for term, count in unresolved_entity_counter.most_common(100):
        hallucination_summary_rows.append({"rollup_type": "unmatched_entity_output", "value": term, "count": count})
    for rel, count in hallucinated_relation_counter.most_common(100):
        hallucination_summary_rows.append({"rollup_type": "raw_relation", "value": rel, "count": count})
    for htype, count in hallucination_type_counter.most_common():
        hallucination_summary_rows.append({"rollup_type": "hallucination_type", "value": htype, "count": count})

    summary_rows = [{"metric": metric, **stats} for metric, stats in aggregate_metrics.items()]

    aggregate_summary = {
        "experiment_root": str(experiment_root),
        "gold_dir": str(gold_dir),
        "ontology_version": ontology_version,
        "runs_scored": len(run_rows),
        "totals": totals,
        "aggregate_metrics": aggregate_metrics,
        "hallucination_rollups": {
            "by_type": hallucination_type_counter.most_common(),
            "top_unresolved_entity_terms": hallucinated_entity_counter.most_common(25),
            "top_unmatched_entity_outputs": unresolved_entity_counter.most_common(25),
            "top_raw_relations": hallucinated_relation_counter.most_common(25),
            "top_raw_subjects": hallucinated_subject_counter.most_common(25),
            "top_raw_objects": hallucinated_object_counter.most_common(25),
        },
        "notes": [
            "Means are macro-style averages across per-patent runs.",
            "Totals preserve raw TP/FP/FN counts for micro-averaging if desired.",
            "Hallucination rollups are intended for normalization dictionary growth and ontology gap analysis.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    write_json(out_dir / "aggregate_summary.json", aggregate_summary)
    write_csv(out_dir / "aggregate_metrics.csv", summary_rows, ["metric", "count", "mean", "median", "min", "max", "std"])

    write_csv(out_dir / "run_metrics.csv", run_rows, [
        "run_label", "ontology_version", "patent_id", "llm_output",
        "entity_precision", "entity_recall", "entity_f1", "entity_tp", "entity_fp", "entity_fn",
        "gold_entity_count", "predicted_entity_count", "unique_resolved_predicted_entity_count", "unique_unresolved_entity_count",
        "triple_precision", "triple_recall", "triple_f1", "triple_tp", "triple_fp", "triple_fn",
        "gold_triple_count", "predicted_triple_count", "unique_resolved_predicted_triple_count",
        "hallucination_count", "hallucination_rate", "macro_f1_entity_triple",
    ])

    write_csv(out_dir / "hallucination_rollup.csv", hallucination_rows, [
        "run_label", "patent_id", "hallucination_type",
        "raw_subject", "raw_relation", "raw_object",
        "resolved_subject_id", "resolved_relation_id", "resolved_object_id",
        "resolved_complete", "matched", "evidence_text", "source_doc",
    ])

    write_csv(out_dir / "hallucination_summary.csv", hallucination_summary_rows, ["rollup_type", "value", "count"])

    write_csv(out_dir / "entity_frequency_rollup.csv", entity_frequency_rows, [
        "entity_id", "preferred_name", "primary_class_id", "match_count", "run_count",
    ])

    write_csv(out_dir / "relation_frequency_rollup.csv", relation_frequency_rows, [
        "subject_id", "subject_name", "relation_id", "object_id", "object_name", "match_count", "run_count",
    ])

    write_csv(out_dir / "unmatched_gold_entities.csv", unmatched_gold_entity_rows, [
        "entity_id", "preferred_name", "primary_class_id", "curation_status", "matched_count", "runs_scored",
    ])

    write_csv(out_dir / "unmatched_gold_triples.csv", unmatched_gold_triple_rows, [
        "triple_id", "subject_id", "subject_name", "relation_id", "object_id", "object_name",
        "curation_status", "notes", "matched_count", "runs_scored",
    ])

    return aggregate_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ontology scoring results across patent runs.")
    parser.add_argument("--experiment-root", required=True, help="Experiment root containing per-run folders.")
    parser.add_argument("--gold-dir", required=True, help="Gold standard root containing entities.csv and triples.csv.")
    parser.add_argument("--out-dir", required=True, help="Directory for aggregate outputs.")
    parser.add_argument("--ontology-version", required=True, help="Version of the ontology to use.")
    args = parser.parse_args()

    summary = aggregate(Path(args.experiment_root), Path(args.gold_dir), Path(args.out_dir), args.ontology_version)

    print(json.dumps({
        "runs_scored": summary["runs_scored"],
        "entity_f1_mean": summary["aggregate_metrics"]["entity_f1"]["mean"],
        "triple_f1_mean": summary["aggregate_metrics"]["triple_f1"]["mean"],
        "hallucination_rate_mean": summary["aggregate_metrics"]["hallucination_rate"]["mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
