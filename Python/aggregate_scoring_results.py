#!/usr/bin/env python3
"""
aggregate_scoring_results.py

Aggregates per-run ontology scoring results into experiment-level summaries.

Expected run structure:

experiment_root/
  <run_label>/
    ontology_output.json
    evaluation.json
    scoring/
      scoring_summary.json
      entity_matches.csv
      triple_matches.csv
      hallucinations.csv

Usage:

python aggregate_scoring_results.py \
  --experiment-root /home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents \
  --out-dir /home/kevin/gx10_share/praxis/data/experiments/exp4_single_doc_ontology_extraction_multiple_patents/aggregate

Outputs:
  - aggregate_summary.json
  - aggregate_summary.csv
  - run_metrics.csv
  - hallucination_rollup.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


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
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 6),
        "median": round(statistics.median(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
    }


def discover_scoring_summaries(experiment_root: Path) -> List[Path]:
    return sorted(experiment_root.glob("*/scoring/scoring_summary.json"))


def infer_patent_id(run_dir: Path, summary: Dict[str, Any]) -> str:
    llm_output = summary.get("llm_output", "")
    if llm_output:
        try:
            output_path = Path(llm_output)
            normalized_schema = output_path.parent / "normalized_schema.json"
            if normalized_schema.exists():
                data = read_json(normalized_schema)
                patent_id = data.get("patent_id")
                if patent_id:
                    return str(patent_id)
        except Exception:
            pass

    return run_dir.name.split("_20")[0]


def aggregate(experiment_root: Path, out_dir: Path) -> Dict[str, Any]:
    scoring_paths = discover_scoring_summaries(experiment_root)

    run_rows: List[Dict[str, Any]] = []
    hallucination_rows: List[Dict[str, Any]] = []

    hallucination_type_counter: Counter[str] = Counter()
    hallucinated_relation_counter: Counter[str] = Counter()
    hallucinated_subject_counter: Counter[str] = Counter()
    hallucinated_object_counter: Counter[str] = Counter()

    for scoring_path in scoring_paths:
        run_dir = scoring_path.parent.parent
        summary = read_json(scoring_path)

        entity = summary.get("entity_metrics", {})
        triple = summary.get("triple_metrics", {})
        overall = summary.get("overall", {})
        patent_id = infer_patent_id(run_dir, summary)

        run_row = {
            "run_label": run_dir.name,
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
            "triple_precision": triple.get("precision", 0),
            "triple_recall": triple.get("recall", 0),
            "triple_f1": triple.get("f1", 0),
            "triple_tp": triple.get("true_positive", 0),
            "triple_fp": triple.get("false_positive", 0),
            "triple_fn": triple.get("false_negative", 0),
            "gold_triple_count": triple.get("gold_triple_count", 0),
            "predicted_triple_count": triple.get("predicted_triple_count", 0),
            "hallucination_count": triple.get("hallucination_count", 0),
            "hallucination_rate": triple.get("hallucination_rate", 0),
            "macro_f1_entity_triple": overall.get("macro_f1_entity_triple", 0),
        }
        run_rows.append(run_row)

        hallucination_path = scoring_path.parent / "hallucinations.csv"
        for row in read_csv(hallucination_path):
            htype = row.get("hallucination_type", "")
            rel = row.get("raw_relation", "")
            subj = row.get("raw_subject", "")
            obj = row.get("raw_object", "")

            hallucination_type_counter[htype] += 1
            hallucinated_relation_counter[rel] += 1
            hallucinated_subject_counter[subj] += 1
            hallucinated_object_counter[obj] += 1

            hallucination_rows.append({
                "run_label": run_dir.name,
                "patent_id": patent_id,
                "hallucination_type": htype,
                "raw_subject": subj,
                "raw_relation": rel,
                "raw_object": obj,
                "resolved_subject_id": row.get("resolved_subject_id", ""),
                "resolved_relation_id": row.get("resolved_relation_id", ""),
                "resolved_object_id": row.get("resolved_object_id", ""),
                "evidence_text": row.get("evidence_text", ""),
                "source_doc": row.get("source_doc", ""),
            })

    metric_fields = [
        "entity_precision",
        "entity_recall",
        "entity_f1",
        "triple_precision",
        "triple_recall",
        "triple_f1",
        "hallucination_rate",
        "macro_f1_entity_triple",
        "predicted_entity_count",
        "predicted_triple_count",
        "hallucination_count",
    ]

    aggregate_metrics = {
        field: summarize([safe_float(row.get(field)) for row in run_rows])
        for field in metric_fields
    }

    totals = {
        "runs_scored": len(run_rows),
        "total_entity_tp": sum(int(row.get("entity_tp", 0)) for row in run_rows),
        "total_entity_fp": sum(int(row.get("entity_fp", 0)) for row in run_rows),
        "total_entity_fn": sum(int(row.get("entity_fn", 0)) for row in run_rows),
        "total_triple_tp": sum(int(row.get("triple_tp", 0)) for row in run_rows),
        "total_triple_fp": sum(int(row.get("triple_fp", 0)) for row in run_rows),
        "total_triple_fn": sum(int(row.get("triple_fn", 0)) for row in run_rows),
        "total_hallucinations": sum(int(row.get("hallucination_count", 0)) for row in run_rows),
    }

    aggregate_summary = {
        "experiment_root": str(experiment_root),
        "runs_scored": len(run_rows),
        "totals": totals,
        "aggregate_metrics": aggregate_metrics,
        "hallucination_rollups": {
            "by_type": hallucination_type_counter.most_common(),
            "top_relations": hallucinated_relation_counter.most_common(20),
            "top_subjects": hallucinated_subject_counter.most_common(20),
            "top_objects": hallucinated_object_counter.most_common(20),
        },
        "notes": [
            "Metrics are aggregated from per-run scoring_summary.json files.",
            "Means are macro-style averages across individual patent runs.",
            "Totals preserve raw TP/FP/FN counts for later micro-averaged calculations.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "aggregate_summary.json", aggregate_summary)

    write_csv(
        out_dir / "run_metrics.csv",
        run_rows,
        [
            "run_label",
            "patent_id",
            "llm_output",
            "entity_precision",
            "entity_recall",
            "entity_f1",
            "entity_tp",
            "entity_fp",
            "entity_fn",
            "gold_entity_count",
            "predicted_entity_count",
            "triple_precision",
            "triple_recall",
            "triple_f1",
            "triple_tp",
            "triple_fp",
            "triple_fn",
            "gold_triple_count",
            "predicted_triple_count",
            "hallucination_count",
            "hallucination_rate",
            "macro_f1_entity_triple",
        ],
    )

    write_csv(
        out_dir / "hallucination_rollup.csv",
        hallucination_rows,
        [
            "run_label",
            "patent_id",
            "hallucination_type",
            "raw_subject",
            "raw_relation",
            "raw_object",
            "resolved_subject_id",
            "resolved_relation_id",
            "resolved_object_id",
            "evidence_text",
            "source_doc",
        ],
    )

    summary_rows = []
    for metric_name, stats in aggregate_metrics.items():
        summary_rows.append({"metric": metric_name, **stats})

    write_csv(
        out_dir / "aggregate_summary.csv",
        summary_rows,
        ["metric", "count", "mean", "median", "min", "max", "std"],
    )

    return aggregate_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ontology scoring results across patent runs.")
    parser.add_argument("--experiment-root", required=True, help="Experiment root containing per-run folders.")
    parser.add_argument("--out-dir", required=True, help="Directory for aggregate outputs.")
    args = parser.parse_args()

    summary = aggregate(
        experiment_root=Path(args.experiment_root),
        out_dir=Path(args.out_dir),
    )

    print(json.dumps({
        "runs_scored": summary["runs_scored"],
        "entity_f1_mean": summary["aggregate_metrics"]["entity_f1"]["mean"],
        "triple_f1_mean": summary["aggregate_metrics"]["triple_f1"]["mean"],
        "hallucination_rate_mean": summary["aggregate_metrics"]["hallucination_rate"]["mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
