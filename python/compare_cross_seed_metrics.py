#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_seed_from_name(name: str) -> str:
    m = re.search(r"seed[_-]?(\d+)", name)
    return m.group(1) if m else ""


def load_metric_means(aggregate_metrics_csv: Path) -> dict[str, float]:
    rows = read_csv(aggregate_metrics_csv)
    out = {}
    for row in rows:
        metric = row.get("metric", "").strip()
        if metric:
            out[metric] = safe_float(row.get("mean"))
    return out


def count_triple_rollup(triple_rollup_csv: Path) -> dict[str, int]:
    rows = read_csv(triple_rollup_csv)

    matched = 0
    resolved_but_not_matched = 0
    unresolved_subject = 0
    unresolved_object = 0
    unresolved_relation = 0

    for row in rows:
        matched_flag = str(row.get("matched", "")).strip().lower() in {"true", "1", "yes", "y"}
        rsid = row.get("resolved_subject_id", "").strip()
        rrid = row.get("resolved_relation_id", "").strip()
        roid = row.get("resolved_object_id", "").strip()

        if matched_flag:
            matched += 1
            continue

        if rsid and rrid and roid:
            resolved_but_not_matched += 1
            continue

        if not rsid:
            unresolved_subject += 1
        if not roid:
            unresolved_object += 1
        if not rrid:
            unresolved_relation += 1

    return {
        "matched_triples": matched,
        "resolved_but_not_matched": resolved_but_not_matched,
        "unresolved_subject": unresolved_subject,
        "unresolved_object": unresolved_object,
        "unresolved_relation": unresolved_relation,
    }


def summarize_metric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "mean": round(statistics.mean(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare aggregate metrics across Experiment 5 seed batches.")
    parser.add_argument("--experiment-root", required=True, help="Root experiment folder containing batch_seed* directories.")
    parser.add_argument("--out-dir", required=True, help="Directory for cross-seed output files.")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_dirs = sorted(experiment_root.glob("seed*/batch*"))

    rows: list[dict[str, Any]] = []

    for batch_dir in batch_dirs:
        aggregate_dir = batch_dir / "aggregate"
        aggregate_metrics_csv = aggregate_dir / "aggregate_metrics.csv"
        triple_rollup_csv = aggregate_dir / "triple_matches_rollup.csv"

        if not aggregate_metrics_csv.exists():
            print(f"Skipping {batch_dir.name}: missing aggregate_metrics.csv")
            continue

        metric_means = load_metric_means(aggregate_metrics_csv)
        triple_counts = count_triple_rollup(triple_rollup_csv)

        row = {
            "seed": parse_seed_from_name(batch_dir.parent.name),
            "batch_dir": batch_dir.name,
            "entity_precision_mean": metric_means.get("entity_precision", 0.0),
            "entity_recall_mean": metric_means.get("entity_recall", 0.0),
            "entity_f1_mean": metric_means.get("entity_f1", 0.0),
            "triple_precision_mean": metric_means.get("triple_precision", 0.0),
            "triple_recall_mean": metric_means.get("triple_recall", 0.0),
            "triple_f1_mean": metric_means.get("triple_f1", 0.0),
            "hallucination_rate_mean": metric_means.get("hallucination_rate", 0.0),
            "macro_f1_entity_triple_mean": metric_means.get("macro_f1_entity_triple", 0.0),
            "predicted_entity_count_mean": metric_means.get("predicted_entity_count", 0.0),
            "predicted_triple_count_mean": metric_means.get("predicted_triple_count", 0.0),
            "hallucination_count_mean": metric_means.get("hallucination_count", 0.0),
            **triple_counts,
        }
        rows.append(row)

    # Per-seed comparison table
    fieldnames = [
        "seed",
        "batch_dir",
        "entity_precision_mean",
        "entity_recall_mean",
        "entity_f1_mean",
        "triple_precision_mean",
        "triple_recall_mean",
        "triple_f1_mean",
        "hallucination_rate_mean",
        "macro_f1_entity_triple_mean",
        "predicted_entity_count_mean",
        "predicted_triple_count_mean",
        "hallucination_count_mean",
        "matched_triples",
        "resolved_but_not_matched",
        "unresolved_subject",
        "unresolved_object",
        "unresolved_relation",
    ]
    write_csv(out_dir / "cross_seed_metrics.csv", rows, fieldnames)

    # Summary across seeds
    summary_metrics = [
        "entity_precision_mean",
        "entity_recall_mean",
        "entity_f1_mean",
        "triple_precision_mean",
        "triple_recall_mean",
        "triple_f1_mean",
        "hallucination_rate_mean",
        "macro_f1_entity_triple_mean",
        "predicted_entity_count_mean",
        "predicted_triple_count_mean",
        "hallucination_count_mean",
        "matched_triples",
        "resolved_but_not_matched",
        "unresolved_subject",
        "unresolved_object",
        "unresolved_relation",
    ]

    summary_rows = []
    for metric in summary_metrics:
        vals = [safe_float(r.get(metric)) for r in rows]
        stats = summarize_metric(vals)
        summary_rows.append({
            "metric": metric,
            "mean": stats["mean"],
            "min": stats["min"],
            "max": stats["max"],
            "std": stats["std"],
        })

    write_csv(
        out_dir / "cross_seed_summary.csv",
        summary_rows,
        ["metric", "mean", "min", "max", "std"],
    )

    print(f"Wrote {out_dir / 'cross_seed_metrics.csv'}")
    print(f"Wrote {out_dir / 'cross_seed_summary.csv'}")


if __name__ == "__main__":
    main()