#!/usr/bin/env python3
"""
aggregate_experiment_results.py

Builds a run-level research dataset from completed corpus ontology induction runs.

The script recursively discovers directories containing ``run_summary.json`` and
combines pipeline metadata, curation/rehydration metrics, and scoring metrics into
one row per run.

Primary outputs:
  - experiment_results.csv
  - experiment_results_by_model.csv
  - aggregate_summary.json
  - aggregation_warnings.csv

Optional output:
  - experiment_results.parquet (requires pandas + pyarrow or fastparquet)

The aggregator is read-only. It never modifies an experiment run.

Expected run structure (files may be absent for incomplete runs):

  corpus_run_.../
    run_summary.json
    corpus_selection.json
    discovery_ontologies/
      batch_001_metadata.json
      ...
    final_ontology/
      curation_metadata.json
      rehydration_metadata.json
      ontology_output.json
    scoring/
      scoring_summary.json

Scorer compatibility:
  - Current terminology: gold_unmatched_count / gold_unmatched_rate
  - Legacy terminology: hallucination_count / hallucination_rate

Legacy scorer values are mapped to gold-unmatched fields and are never
reinterpreted as provenance-based hallucination metrics.

Example:
  python aggregate_experiment_results.py \
    --experiment-root /path/to/experiments \
    --out-dir /path/to/experiments/aggregate \
    --include-unscored

Version 1.4 aligns aggregation with the frozen Experiment 12 evaluation design and deterministic H3 v2.0 protocol:
  - prompt condition is first-class and model summaries are condition-specific
  - scorer v3 relation macro precision/recall/F1 are first-class RQ2 metrics
  - pooled/global triple F1 is retained as a diagnostic micro metric
  - H3 source-grounding summaries are read ONLY from evaluator v2.0
  - H3 is deterministic: every assertion is SUPPORTED or UNSUPPORTED; no adjudication/pending-review semantics remain
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional


AGGREGATOR_VERSION = "1.5.2"


# Column order is explicit so the CSV remains stable across runs.
RESULT_COLUMNS = [
    # Run identity and status
    "run_id",
    "run_label",
    "run_dir",
    "experiment_name",
    "notes",
    "created_at_utc",
    "run_complete",
    "pipeline_completion_status",
    "recovery_status",
    "recovery_audit_path",
    "scoring_complete",
    "artifact_warning_count",

    # Frozen configuration
    "pipeline_version",
    "ontology_version",
    "provider",
    "provider_source",
    "model",
    "prompt_condition",
    "reasoning_effort",
    "sample_seed",
    "sample_size",
    "batch_size",
    "batch_count",
    "claims_to_use",
    "chunks_to_use",
    "patent_selection_mode",
    "discovery_protocol_version",
    "entity_prompt_version",
    "relation_prompt_version",
    "curation_prompt_version",
    "entity_prompt_hash",
    "relation_prompt_hash",
    "curation_prompt_hash",
    "corpus_selection_hash",

    # Discovery and consolidation
    "discovery_entity_total",
    "discovery_triple_total",
    "discovery_unique_entity_count",
    "discovery_unique_triple_count",
    "discovery_unique_relation_count",
    "discovery_entity_duplicate_rate",
    "discovery_triple_duplicate_rate",
    "discovery_entities_in_multiple_batches",
    "discovery_triples_in_multiple_batches",
    "consolidated_entity_count",
    "consolidated_triple_count",
    "removed_duplicate_entity_count",
    "removed_duplicate_or_invalid_triple_count",
    "discovery_invalid_endpoint_triple_count",
    "discovery_invalid_endpoint_triple_rate",

    # Semantic refinement and final ontology
    "semantic_entity_count",
    "semantic_triple_count",
    "final_entity_count",
    "final_triple_count",
    "final_unique_relation_count",
    "entity_retention_ratio_from_raw",
    "entity_retention_ratio_from_unique",
    "triple_retention_ratio_from_raw",
    "triple_retention_ratio_from_unique",
    "retained_exact_entity_count",
    "likely_curated_entity_count",
    "removed_entity_count",
    "added_by_curation_entity_count",

    # Rehydration / lineage quantities (not a provenance audit)
    "final_entity_evidence_count",
    "final_triple_evidence_count",
    "final_supporting_patent_count",
    "merged_entity_count",
    "merged_triple_count",
    "removed_entity_source_count",
    "removed_triple_source_count",
    "semantic_invalid_endpoint_triple_count",

    # Gold-standard entity evaluation
    "entity_tp",
    "entity_fp",
    "entity_fn",
    "entity_precision",
    "entity_recall",
    "entity_f1",
    "gold_entity_count",
    "predicted_entity_count",
    "unique_resolved_predicted_entity_count",
    "unique_unresolved_entity_count",
    "unique_matched_entity_count",

    # Gold-standard triple evaluation
    "triple_tp",
    "triple_fp",
    "triple_fn",
    "triple_precision",
    "triple_recall",
    "triple_f1",
    "relation_micro_precision",
    "relation_micro_recall",
    "relation_micro_f1",
    "relation_macro_precision",
    "relation_macro_recall",
    "relation_macro_f1",
    "relation_type_count",
    "gold_triple_count",
    "predicted_triple_count",
    "unique_resolved_predicted_triple_count",
    "gold_unmatched_count",
    "gold_unmatched_rate",
    "gold_unmatched_metric_source",
    "macro_f1_entity_triple",

    # H3 source-grounding hallucination evaluation
    "h3_protocol",
    "h3_evaluator_version",
    "h3_scoring_complete",
    "h3_input_patent_count",
    "h3_entity_total_assertions",
    "h3_entity_supported_assertions",
    "h3_entity_unsupported_assertions",
    "h3_entity_hallucination_rate",
    "h3_relation_total_assertions",
    "h3_relation_supported_assertions",
    "h3_relation_unsupported_assertions",
    "h3_relation_hallucination_rate",
    "h3_combined_total_assertions",
    "h3_combined_supported_assertions",
    "h3_combined_unsupported_assertions",
    "h3_combined_hallucination_rate",
    "h3_summary_path",

    # JSON validity / parsing
    "valid_curation_json",
    "curation_parse_error",
    "discovery_valid_json",
    "discovery_parse_error_count",

    # Runtime derived from metadata timestamps
    "discovery_runtime_seconds",
    "curation_runtime_seconds",
    "pipeline_runtime_seconds",

    # Artifact paths/hashes useful for auditability
    "final_ontology_path",
    "scoring_summary_path",
    "rehydration_metadata_path",
    "ontology_output_hash",
]

MODEL_SUMMARY_COLUMNS = [
    "experiment_name",
    "provider",
    "model",
    "prompt_condition",
    "run_count",

    "entity_precision_mean",
    "entity_precision_std",
    "entity_recall_mean",
    "entity_recall_std",
    "entity_f1_mean",
    "entity_f1_std",

    "triple_precision_mean",
    "triple_precision_std",
    "triple_recall_mean",
    "triple_recall_std",
    "triple_f1_mean",
    "triple_f1_std",

    "relation_macro_precision_mean",
    "relation_macro_precision_std",
    "relation_macro_recall_mean",
    "relation_macro_recall_std",
    "relation_macro_f1_mean",
    "relation_macro_f1_std",

    "h3_combined_hallucination_rate_mean",
    "h3_combined_hallucination_rate_std",
    "h3_complete_run_count",

    "gold_unmatched_rate_mean",
    "gold_unmatched_rate_std",

    "final_entity_count_mean",
    "final_entity_count_std",
    "final_triple_count_mean",
    "final_triple_count_std",

    "discovery_runtime_seconds_mean",
    "discovery_runtime_seconds_std",
    "curation_runtime_seconds_mean",
    "curation_runtime_seconds_std",
    "pipeline_runtime_seconds_mean",
    "pipeline_runtime_seconds_std",

    "discovery_invalid_endpoint_triple_count_mean",
    "discovery_invalid_endpoint_triple_count_std",
    "discovery_invalid_endpoint_triple_rate_mean",
    "discovery_invalid_endpoint_triple_rate_std",

    "semantic_invalid_endpoint_triple_count_mean",
    "semantic_invalid_endpoint_triple_count_std",

    "valid_curation_run_count",
    "discovery_valid_run_count",
    "total_artifact_warning_count",
]

WARNING_COLUMNS = [
    "run_id",
    "run_label",
    "run_dir",
    "artifact",
    "warning_type",
    "message",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate corpus ontology induction runs into one run-level CSV."
        )
    )
    parser.add_argument(
        "--experiment-root",
        required=True,
        help=(
            "Directory containing one experiment or a tree of experiments. "
            "Every run is identified by a run_summary.json file."
        ),
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory for aggregate outputs.",
    )
    parser.add_argument(
        "--include-unscored",
        action="store_true",
        help=(
            "Include completed pipeline runs even when scoring/scoring_summary.json "
            "is missing. Without this flag, unscored runs are skipped."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit with a non-zero status if any required artifact is missing or "
            "malformed. By default, warnings are recorded and aggregation continues."
        ),
    )
    parser.add_argument(
        "--write-parquet",
        action="store_true",
        help=(
            "Also write experiment_results.parquet. Requires pandas and a parquet "
            "engine such as pyarrow."
        ),
    )
    parser.add_argument(
        "--exclude-recovered", action="store_true",
        help="Exclude audited recovered runs for sensitivity analysis.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON value must be an object: {path}")
    return data


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: csv_value(row.get(name)) for name in fieldnames})


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def get_path(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def first_non_none(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def safe_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_datetime(value: Any) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def elapsed_seconds(start: Any, finish: Any) -> Optional[float]:
    start_dt = parse_datetime(start)
    finish_dt = parse_datetime(finish)
    if start_dt is None or finish_dt is None:
        return None
    seconds = (finish_dt - start_dt).total_seconds()
    if seconds < 0:
        return None
    return round(seconds, 6)


def discover_run_summaries(root: Path) -> list[Path]:
    """Discover normal runs and audited recoveries, once per run directory."""
    dirs: set[Path] = set()
    for path in root.rglob("run_summary.json"):
        if path.parent.name.startswith("corpus_run_") and "__MACOSX" not in path.parts:
            dirs.add(path.parent)
    for path in root.rglob("recovery_audit.json"):
        if (path.parent.name == "final_ontology"
                and path.parent.parent.name.startswith("corpus_run_")
                and "__MACOSX" not in path.parts):
            dirs.add(path.parent.parent)
    return [directory / "run_summary.json" for directory in sorted(dirs)]


def recovery_artifacts(run_dir: Path) -> tuple[bool, dict[str, Path], dict[str, Any], str]:
    """Return eligibility and paths for a fully evaluated, audited recovery.

    Invalid or incomplete recoveries are not substituted for ordinary artifacts.
    """
    paths = {
        "audit": run_dir / "final_ontology" / "recovery_audit.json",
        "ontology": run_dir / "final_ontology" / "ontology_output_recovered.json",
        "rehydration": run_dir / "final_ontology" / "rehydration_metadata_recovered.json",
        "scoring": run_dir / "analysis" / "recovered_scoring" / "scoring_summary.json",
        "h3": run_dir / "analysis" / "recovered_hallucination_scoring" / "hallucination_summary.json",
    }
    if not paths["audit"].is_file():
        return False, paths, {}, "no_audit"
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        return False, paths, {}, "missing: " + ", ".join(missing)
    try:
        data = {name: read_json(path) for name, path in paths.items()}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return False, paths, {}, f"invalid JSON: {exc}"
    audit, ontology, scoring, h3, rehyd = (
        data["audit"], data["ontology"], data["scoring"],
        data["h3"], data["rehydration"],
    )
    if not all(audit.get(key) for key in (
        "timestamp_utc", "recovery_reason", "original_refinement_file",
        "recovered_refinement_file", "original_source_triple_ids",
        "recovered_source_triple_ids", "justification",
    )):
        return False, paths, data, "incomplete recovery audit"
    if not (isinstance(ontology.get("entities"), list)
            and isinstance(ontology.get("triples"), list)):
        return False, paths, data, "recovered ontology missing entities/triples arrays"
    if (safe_int(rehyd.get("final_entity_count")) != len(ontology["entities"])
            or safe_int(rehyd.get("final_triple_count")) != len(ontology["triples"])):
        return False, paths, data, "rehydration counts differ from recovered ontology"
    if not (isinstance(scoring.get("entity_metrics"), dict)
            and isinstance(scoring.get("triple_metrics"), dict)
            and isinstance(scoring.get("overall"), dict)
            and scoring["entity_metrics"].get("f1") is not None
            and scoring["overall"].get("relation_f1_macro") is not None):
        return False, paths, data, "incomplete recovered scoring summary"
    if not (h3.get("protocol") == "source_grounding_hallucination_v2.0"
            and isinstance(h3.get("combined"), dict)
            and h3["combined"].get("hallucination_rate") is not None
            and safe_int(h3["combined"].get("total_assertions"))
            == len(ontology["entities"]) + len(ontology["triples"])):
        return False, paths, data, "incomplete or inconsistent recovered H3 summary"
    return True, paths, data, "validated"


def load_optional_json(
    path: Path,
    *,
    run_context: dict[str, str],
    warnings: list[dict[str, Any]],
    required: bool = False,
) -> dict[str, Any]:
    if not path.exists():
        if required:
            warnings.append(
                {
                    **run_context,
                    "artifact": str(path),
                    "warning_type": "missing_artifact",
                    "message": "Required JSON artifact was not found.",
                }
            )
        return {}

    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        warnings.append(
            {
                **run_context,
                "artifact": str(path),
                "warning_type": "malformed_json",
                "message": str(exc),
            }
        )
        return {}

def summary_mean(
    rows: list[dict[str, Any]],
    column: str,
) -> Optional[float]:
    summary = numeric_summary(
        rows,
        column,
    )
    return summary["mean"]


def summary_std(
    rows: list[dict[str, Any]],
    column: str,
) -> Optional[float]:
    summary = numeric_summary(
        rows,
        column,
    )
    return summary["sample_standard_deviation"]


def batch_metadata_paths(run_dir: Path) -> list[Path]:
    discovery_dir = run_dir / "discovery_ontologies"
    if not discovery_dir.exists():
        return []
    return sorted(discovery_dir.glob("batch_*_metadata.json"))

def build_model_summary_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Aggregate run-level results into one descriptive row
    per experiment and model.
    """
    grouped_rows: dict[
        tuple[str, str, str, str],
        list[dict[str, Any]],
    ] = {}

    for row in rows:
        experiment_name = str(
            row.get("experiment_name") or ""
        )

        provider = str(
            row.get("provider") or "unknown"
        )

        model = str(
            row.get("model") or ""
        )

        prompt_condition = str(
            row.get("prompt_condition") or "unknown"
        )

        group_key = (
            experiment_name,
            provider,
            model,
            prompt_condition,
        )

        grouped_rows.setdefault(
            group_key,
            [],
        ).append(row)

    model_summary_rows: list[
        dict[str, Any]
    ] = []

    for (
        experiment_name,
        provider,
        model,
        prompt_condition,
    ), model_rows in sorted(
        grouped_rows.items()
    ):
        model_summary_rows.append(
            {
                "experiment_name": experiment_name,
                "provider": provider,
                "model": model,
                "prompt_condition": prompt_condition,
                "run_count": len(model_rows),

                "entity_precision_mean": summary_mean(
                    model_rows,
                    "entity_precision",
                ),
                "entity_precision_std": summary_std(
                    model_rows,
                    "entity_precision",
                ),
                "entity_recall_mean": summary_mean(
                    model_rows,
                    "entity_recall",
                ),
                "entity_recall_std": summary_std(
                    model_rows,
                    "entity_recall",
                ),
                "entity_f1_mean": summary_mean(
                    model_rows,
                    "entity_f1",
                ),
                "entity_f1_std": summary_std(
                    model_rows,
                    "entity_f1",
                ),

                "triple_precision_mean": summary_mean(
                    model_rows,
                    "triple_precision",
                ),
                "triple_precision_std": summary_std(
                    model_rows,
                    "triple_precision",
                ),
                "triple_recall_mean": summary_mean(
                    model_rows,
                    "triple_recall",
                ),
                "triple_recall_std": summary_std(
                    model_rows,
                    "triple_recall",
                ),
                "triple_f1_mean": summary_mean(
                    model_rows,
                    "triple_f1",
                ),
                "triple_f1_std": summary_std(
                    model_rows,
                    "triple_f1",
                ),

                "relation_macro_precision_mean": summary_mean(
                    model_rows,
                    "relation_macro_precision",
                ),
                "relation_macro_precision_std": summary_std(
                    model_rows,
                    "relation_macro_precision",
                ),
                "relation_macro_recall_mean": summary_mean(
                    model_rows,
                    "relation_macro_recall",
                ),
                "relation_macro_recall_std": summary_std(
                    model_rows,
                    "relation_macro_recall",
                ),
                "relation_macro_f1_mean": summary_mean(
                    model_rows,
                    "relation_macro_f1",
                ),
                "relation_macro_f1_std": summary_std(
                    model_rows,
                    "relation_macro_f1",
                ),

                "h3_combined_hallucination_rate_mean": summary_mean(
                    model_rows,
                    "h3_combined_hallucination_rate",
                ),
                "h3_combined_hallucination_rate_std": summary_std(
                    model_rows,
                    "h3_combined_hallucination_rate",
                ),
                "h3_complete_run_count": sum(
                    bool(r.get("h3_scoring_complete")) for r in model_rows
                ),

                "gold_unmatched_rate_mean": summary_mean(
                    model_rows,
                    "gold_unmatched_rate",
                ),
                "gold_unmatched_rate_std": summary_std(
                    model_rows,
                    "gold_unmatched_rate",
                ),

                "final_entity_count_mean": summary_mean(
                    model_rows,
                    "final_entity_count",
                ),
                "final_entity_count_std": summary_std(
                    model_rows,
                    "final_entity_count",
                ),
                "final_triple_count_mean": summary_mean(
                    model_rows,
                    "final_triple_count",
                ),
                "final_triple_count_std": summary_std(
                    model_rows,
                    "final_triple_count",
                ),

                "discovery_runtime_seconds_mean": summary_mean(
                    model_rows,
                    "discovery_runtime_seconds",
                ),
                "discovery_runtime_seconds_std": summary_std(
                    model_rows,
                    "discovery_runtime_seconds",
                ),
                "curation_runtime_seconds_mean": summary_mean(
                    model_rows,
                    "curation_runtime_seconds",
                ),
                "curation_runtime_seconds_std": summary_std(
                    model_rows,
                    "curation_runtime_seconds",
                ),
                "pipeline_runtime_seconds_mean": summary_mean(
                    model_rows,
                    "pipeline_runtime_seconds",
                ),
                "pipeline_runtime_seconds_std": summary_std(
                    model_rows,
                    "pipeline_runtime_seconds",
                ),

                "discovery_invalid_endpoint_triple_count_mean": (
                    summary_mean(
                        model_rows,
                        (
                            "discovery_invalid_endpoint_"
                            "triple_count"
                        ),
                    )
                ),
                "discovery_invalid_endpoint_triple_count_std": (
                    summary_std(
                        model_rows,
                        (
                            "discovery_invalid_endpoint_"
                            "triple_count"
                        ),
                    )
                ),
                "discovery_invalid_endpoint_triple_rate_mean": (
                    summary_mean(
                        model_rows,
                        (
                            "discovery_invalid_endpoint_"
                            "triple_rate"
                        ),
                    )
                ),
                "discovery_invalid_endpoint_triple_rate_std": (
                    summary_std(
                        model_rows,
                        (
                            "discovery_invalid_endpoint_"
                            "triple_rate"
                        ),
                    )
                ),

                "semantic_invalid_endpoint_triple_count_mean": (
                    summary_mean(
                        model_rows,
                        (
                            "semantic_invalid_endpoint_"
                            "triple_count"
                        ),
                    )
                ),
                "semantic_invalid_endpoint_triple_count_std": (
                    summary_std(
                        model_rows,
                        (
                            "semantic_invalid_endpoint_"
                            "triple_count"
                        ),
                    )
                ),

                "valid_curation_run_count": sum(
                    bool(
                        row.get(
                            "valid_curation_json"
                        )
                    )
                    for row in model_rows
                ),

                "discovery_valid_run_count": sum(
                    bool(
                        row.get(
                            "discovery_valid_json"
                        )
                    )
                    for row in model_rows
                ),

                "total_artifact_warning_count": sum(
                    safe_int(
                        row.get(
                            "artifact_warning_count"
                        )
                    )
                    or 0
                    for row in model_rows
                ),
            }
        )

    return model_summary_rows


def summarize_discovery_runtime(
    run_dir: Path,
    *,
    run_context: dict[str, str],
    warnings: list[dict[str, Any]],
) -> tuple[
    Optional[float],
    Optional[bool],
    int,
    int,
    Optional[float],
]:
    """Return total API elapsed time, all-valid flag, and parse-error count."""
    total_seconds = 0.0
    found_duration = False
    validity_values: list[bool] = []
    parse_error_count = 0
    removed_invalid_endpoint_count = 0
    retained_triple_count = 0

    for path in batch_metadata_paths(run_dir):
        metadata = load_optional_json(
            path,
            run_context=run_context,
            warnings=warnings,
        )
        if not metadata:
            continue

        for prefix in ("entity", "relation"):
            duration = elapsed_seconds(
                metadata.get(f"{prefix}_started_at_utc"),
                metadata.get(f"{prefix}_finished_at_utc"),
            )
            if duration is not None:
                total_seconds += duration
                found_duration = True

            valid = metadata.get(f"{prefix}_valid_json")
            if isinstance(valid, bool):
                validity_values.append(valid)

            removed_count = safe_int(
                metadata.get(
                    "removed_invalid_endpoint_triple_count"
                )
            )

            if removed_count is not None:
                removed_invalid_endpoint_count += removed_count

            batch_triple_count = safe_int(
                metadata.get("triple_count")
            )

            if batch_triple_count is not None:
                retained_triple_count += batch_triple_count

            parse_error = metadata.get(f"{prefix}_parse_error")
            if parse_error:
                parse_error_count += 1

    all_valid: Optional[bool]
    if validity_values:
        all_valid = all(validity_values)
    else:
        all_valid = None

    total_relationship_candidates = (
        retained_triple_count
        + removed_invalid_endpoint_count
    )

    invalid_endpoint_rate = (
        round(
            removed_invalid_endpoint_count
            / total_relationship_candidates,
            6,
        )
        if total_relationship_candidates
        else None
    )

    return (
        round(total_seconds, 6) if found_duration else None,
        all_valid,
        parse_error_count,
        removed_invalid_endpoint_count,
        invalid_endpoint_rate,
    )


def extract_gold_unmatched_metrics(
    triple_metrics: dict[str, Any],
    overall: dict[str, Any],
) -> tuple[Any, Any, str]:
    """
    Return gold-unmatched count/rate with explicit provenance of the field name.

    Legacy scorers called these values hallucination_count/rate. They represented
    disagreement with the gold standard, so the aggregator maps them to the new,
    neutral terminology and labels their source as legacy.
    """
    if "gold_unmatched_count" in triple_metrics or "gold_unmatched_rate" in triple_metrics:
        return (
            triple_metrics.get("gold_unmatched_count"),
            first_non_none(
                triple_metrics.get("gold_unmatched_rate"),
                overall.get("triple_gold_unmatched_rate"),
            ),
            "gold_unmatched_fields",
        )

    if "hallucination_count" in triple_metrics or "hallucination_rate" in triple_metrics:
        return (
            triple_metrics.get("hallucination_count"),
            first_non_none(
                triple_metrics.get("hallucination_rate"),
                overall.get("triple_hallucination_rate"),
            ),
            "legacy_hallucination_fields_reinterpreted_as_gold_unmatched",
        )

    return (None, None, "missing")


def build_run_row(
    run_summary_path: Path,
    warnings: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    run_dir = run_summary_path.parent
    run_label = run_dir.name
    run_id = run_label
    context = {
        "run_id": run_id,
        "run_label": run_label,
        "run_dir": str(run_dir),
    }

    eligible, recovery_paths, recovery_data, recovery_reason = recovery_artifacts(run_dir)
    has_audit = recovery_paths["audit"].exists()
    if has_audit and not eligible:
        warnings.append({**context, "artifact": str(recovery_paths["audit"]),
                         "warning_type": "invalid_recovery", "message": recovery_reason})

    run_summary = load_optional_json(
        run_summary_path,
        run_context=context,
        warnings=warnings,
        required=not eligible,
    )
    corpus_selection = load_optional_json(
        run_dir / "corpus_selection.json",
        run_context=context,
        warnings=warnings,
    )
    discovery_summary = load_optional_json(
        run_dir / "analysis" / "discovery_stage_summary.json",
        run_context=context,
        warnings=warnings,
    )
    curation_effect = load_optional_json(
        run_dir / "analysis" / "curation_effect_summary.json",
        run_context=context,
        warnings=warnings,
    )
    curation_metadata = load_optional_json(
        run_dir / "final_ontology" / "curation_metadata.json",
        run_context=context,
        warnings=warnings,
    )
    rehydration_metadata = load_optional_json(
        (recovery_paths["rehydration"] if eligible else run_dir / "final_ontology" / "rehydration_metadata.json"),
        run_context=context,
        warnings=warnings,
    )
    scoring_path = (recovery_paths["scoring"] if eligible
                    else run_dir / "scoring" / "scoring_summary.json")
    scoring_summary = load_optional_json(
        scoring_path,
        run_context=context,
        warnings=warnings,
    )

    h3_path = (recovery_paths["h3"] if eligible
               else run_dir / "hallucination_scoring_v2_0" / "hallucination_summary.json")
    h3_summary = load_optional_json(
        h3_path,
        run_context=context,
        warnings=warnings,
    ) if h3_path.exists() else {}
    if not isinstance(h3_summary, dict):
        h3_summary = {}
    h3_entity = h3_summary.get("entity", {})
    h3_relation = h3_summary.get("relation", {})
    h3_combined = h3_summary.get("combined", {})
    if not isinstance(h3_entity, dict):
        h3_entity = {}
    if not isinstance(h3_relation, dict):
        h3_relation = {}
    if not isinstance(h3_combined, dict):
        h3_combined = {}

    entity_metrics = scoring_summary.get("entity_metrics", {})
    triple_metrics = scoring_summary.get("triple_metrics", {})
    overall = scoring_summary.get("overall", {})
    if not isinstance(entity_metrics, dict):
        entity_metrics = {}
    if not isinstance(triple_metrics, dict):
        triple_metrics = {}
    if not isinstance(overall, dict):
        overall = {}

    gold_unmatched_count, gold_unmatched_rate, unmatched_source = (
        extract_gold_unmatched_metrics(triple_metrics, overall)
    )

    (
        discovery_runtime,
        discovery_valid_json,
        discovery_parse_error_count,
        discovery_invalid_endpoint_count,
        discovery_invalid_endpoint_rate,
    ) = summarize_discovery_runtime(
        run_dir,
        run_context=context,
        warnings=warnings,
    )
    curation_runtime = elapsed_seconds(
        curation_metadata.get("started_at_utc"),
        curation_metadata.get("finished_at_utc"),
    )
    pipeline_runtime = None
    if discovery_runtime is not None or curation_runtime is not None:
        pipeline_runtime = round(
            (discovery_runtime or 0.0) + (curation_runtime or 0.0),
            6,
        )

    patent_selection = run_summary.get("patent_selection", {})
    if not isinstance(patent_selection, dict):
        patent_selection = {}

    # Curation-effect files have changed slightly during development. Prefer the
    # stable values copied into run_summary, then fall back to nested metrics.
    effect_metrics = curation_effect.get("metrics", curation_effect)
    if not isinstance(effect_metrics, dict):
        effect_metrics = {}

    model = str(
        first_non_none(
            run_summary.get("model"),
            curation_metadata.get("model"),
            default="",
        )
    ).strip()

    provider = first_non_none(
        run_summary.get("provider"),
        curation_metadata.get("provider"),
        default=None,
    )

    provider_source = "recorded"

    if provider is not None:
        provider = str(provider).strip().lower()

    if not provider:
        known_openai_models = {
            "gpt-4.1",
            "gpt-5.5",
            "o3",
        }
        if model in known_openai_models:
            provider = "openai"
            provider_source = "legacy_inferred_from_model"
        else:
            provider = "unknown"
            provider_source = "unavailable"

    row: dict[str, Any] = {
        "run_id": run_id,
        "run_label": run_label,
        "run_dir": str(run_dir),
        "experiment_name": first_non_none(
            run_summary.get("experiment_name"),
            corpus_selection.get("experiment_name"),
        ),
        "provider": provider,
        "provider_source": provider_source,
        "model": model,
        "notes": first_non_none(
            run_summary.get("notes"),
            corpus_selection.get("notes"),
        ),
        "created_at_utc": first_non_none(
            run_summary.get("created_at_utc"),
            corpus_selection.get("created_at_utc"),
        ),
        "run_complete": bool(run_summary),
        "pipeline_completion_status": ("failed_validation_recovered" if eligible
                                       and not run_summary else "summary_present"
                                       if run_summary else "no_completion_summary"),
        "recovery_status": "validated_recovery" if eligible else
                           "invalid_recovery" if has_audit else "not_recovered",
        "recovery_audit_path": str(recovery_paths["audit"]) if has_audit else None,
        "scoring_complete": bool(scoring_summary),

        "pipeline_version": first_non_none(
            run_summary.get("extraction_version"),
            corpus_selection.get("extraction_version"),
        ),
        "ontology_version": first_non_none(
            run_summary.get("ontology_version"),
            scoring_summary.get("ontology_version"),
            corpus_selection.get("ontology_version"),
        ),
        "prompt_condition": first_non_none(
            run_summary.get("prompt_condition"),
            corpus_selection.get("prompt_condition") if isinstance(corpus_selection, dict) else None,
        ),
        "reasoning_effort": first_non_none(
            run_summary.get("reasoning_effort"),
            corpus_selection.get("reasoning_effort") if isinstance(corpus_selection, dict) else None,
        ),
        "model": first_non_none(
            run_summary.get("model"),
            curation_metadata.get("model"),
            corpus_selection.get("model"),
        ),
        "sample_seed": first_non_none(
            run_summary.get("sample_seed"),
            corpus_selection.get("sample_seed"),
            patent_selection.get("seed"),
        ),
        "sample_size": first_non_none(
            run_summary.get("sample_size"),
            corpus_selection.get("sample_size"),
            patent_selection.get("sample_size"),
        ),
        "batch_size": first_non_none(
            run_summary.get("batch_size"),
            corpus_selection.get("batch_size"),
            patent_selection.get("batch_size"),
        ),
        "batch_count": first_non_none(
            run_summary.get("discovery_batch_count"),
            patent_selection.get("batch_count"),
            len(corpus_selection.get("patent_batches", []))
            if isinstance(corpus_selection.get("patent_batches"), list)
            else None,
        ),
        "claims_to_use": first_non_none(
            run_summary.get("claims_to_use"),
            corpus_selection.get("claims_to_use"),
        ),
        "chunks_to_use": first_non_none(
            run_summary.get("chunks_to_use"),
            corpus_selection.get("chunks_to_use"),
        ),
        "patent_selection_mode": patent_selection.get("mode"),
        "discovery_protocol_version": run_summary.get(
            "discovery_protocol_version"
        ),
        "entity_prompt_version": first_non_none(
            run_summary.get("entity_prompt_version"),
            corpus_selection.get("entity_prompt_version")),
        "relation_prompt_version": first_non_none(
            run_summary.get("relation_prompt_version"),
            corpus_selection.get("relation_prompt_version"),
            corpus_selection.get("relationship_prompt_version")),
        "curation_prompt_version": first_non_none(
            run_summary.get("curation_prompt_version"),
            curation_metadata.get("curation_prompt_version"),
            corpus_selection.get("curation_prompt_version"),
        ),
        "entity_prompt_hash": run_summary.get("entity_prompt_hash"),
        "relation_prompt_hash": run_summary.get("relation_prompt_hash"),
        "curation_prompt_hash": run_summary.get("curation_prompt_hash"),
        "corpus_selection_hash": run_summary.get("corpus_selection_hash"),

        "discovery_entity_total": first_non_none(
            run_summary.get("discovery_entity_total"),
            curation_metadata.get("discovery_entity_total"),
            discovery_summary.get("entity_total"),
        ),
        "discovery_triple_total": first_non_none(
            run_summary.get("discovery_triple_total"),
            curation_metadata.get("discovery_triple_total"),
            discovery_summary.get("triple_total"),
        ),
        "discovery_unique_entity_count": first_non_none(
            run_summary.get("discovery_unique_entity_count"),
            discovery_summary.get("unique_entity_count"),
        ),
        "discovery_unique_triple_count": first_non_none(
            run_summary.get("discovery_unique_triple_count"),
            discovery_summary.get("unique_triple_count"),
        ),
        "discovery_unique_relation_count": first_non_none(
            run_summary.get("discovery_unique_relation_count"),
            discovery_summary.get("unique_relation_count"),
        ),
        "discovery_entity_duplicate_rate": first_non_none(
            run_summary.get("discovery_entity_duplicate_rate"),
            discovery_summary.get("entity_duplicate_rate"),
        ),
        "discovery_triple_duplicate_rate": first_non_none(
            run_summary.get("discovery_triple_duplicate_rate"),
            discovery_summary.get("triple_duplicate_rate"),
        ),
        "discovery_entities_in_multiple_batches": first_non_none(
            run_summary.get("discovery_entities_in_multiple_batches"),
            discovery_summary.get("entities_in_multiple_batches"),
        ),
        "discovery_triples_in_multiple_batches": first_non_none(
            run_summary.get("discovery_triples_in_multiple_batches"),
            discovery_summary.get("triples_in_multiple_batches"),
        ),
        "consolidated_entity_count": first_non_none(
            curation_metadata.get("consolidated_entity_count"),
            rehydration_metadata.get("consolidated_entity_count"),
        ),
        "consolidated_triple_count": first_non_none(
            curation_metadata.get("consolidated_triple_count"),
            rehydration_metadata.get("consolidated_triple_count"),
        ),
        "removed_duplicate_entity_count": curation_metadata.get(
            "removed_duplicate_entity_count"
        ),
        "removed_duplicate_or_invalid_triple_count": curation_metadata.get(
            "removed_duplicate_or_invalid_triple_count"
        ),
                "discovery_invalid_endpoint_triple_count": (
            discovery_invalid_endpoint_count
        ),

        "discovery_invalid_endpoint_triple_rate": (
            discovery_invalid_endpoint_rate
        ),

        "semantic_entity_count": first_non_none(
            curation_metadata.get("semantic_entity_count"),
            rehydration_metadata.get("semantic_entity_count"),
        ),
        "semantic_triple_count": first_non_none(
            curation_metadata.get("semantic_triple_count"),
            rehydration_metadata.get("semantic_triple_count"),
        ),
        "final_entity_count": first_non_none(
            run_summary.get("final_entity_count"),
            curation_metadata.get("final_entity_count"),
            rehydration_metadata.get("final_entity_count"),
        ),
        "final_triple_count": first_non_none(
            run_summary.get("final_triple_count"),
            curation_metadata.get("final_triple_count"),
            rehydration_metadata.get("final_triple_count"),
        ),
        "final_unique_relation_count": first_non_none(
            run_summary.get("final_unique_relation_count"),
            effect_metrics.get("final_unique_relation_count"),
        ),
        "entity_retention_ratio_from_raw": first_non_none(
            run_summary.get("entity_retention_ratio_from_raw"),
            effect_metrics.get("entity_retention_ratio_from_raw"),
        ),
        "entity_retention_ratio_from_unique": first_non_none(
            run_summary.get("entity_retention_ratio_from_unique"),
            effect_metrics.get("entity_retention_ratio_from_unique"),
        ),
        "triple_retention_ratio_from_raw": first_non_none(
            run_summary.get("triple_retention_ratio_from_raw"),
            effect_metrics.get("triple_retention_ratio_from_raw"),
        ),
        "triple_retention_ratio_from_unique": first_non_none(
            run_summary.get("triple_retention_ratio_from_unique"),
            effect_metrics.get("triple_retention_ratio_from_unique"),
        ),
        "retained_exact_entity_count": first_non_none(
            run_summary.get("retained_exact_entity_count"),
            effect_metrics.get("retained_exact_count"),
        ),
        "likely_curated_entity_count": first_non_none(
            run_summary.get("likely_curated_entity_count"),
            effect_metrics.get("likely_merged_count"),
        ),
        "removed_entity_count": first_non_none(
            run_summary.get("removed_entity_count"),
            effect_metrics.get("removed_count"),
        ),
        "added_by_curation_entity_count": first_non_none(
            run_summary.get("added_by_curation_entity_count"),
            effect_metrics.get("added_by_curation_count"),
        ),

        "final_entity_evidence_count": first_non_none(
            curation_metadata.get("final_entity_evidence_count"),
            rehydration_metadata.get("final_entity_evidence_count"),
        ),
        "final_triple_evidence_count": first_non_none(
            curation_metadata.get("final_triple_evidence_count"),
            rehydration_metadata.get("final_triple_evidence_count"),
        ),
        "final_supporting_patent_count": first_non_none(
            curation_metadata.get("final_supporting_patent_count"),
            rehydration_metadata.get("final_supporting_patent_count"),
        ),
        "merged_entity_count": first_non_none(
            curation_metadata.get("merged_entity_count"),
            rehydration_metadata.get("merged_entity_count"),
        ),
        "merged_triple_count": first_non_none(
            curation_metadata.get("merged_triple_count"),
            rehydration_metadata.get("merged_triple_count"),
        ),
        "removed_entity_source_count": first_non_none(
            curation_metadata.get("removed_entity_source_count"),
            rehydration_metadata.get("removed_entity_source_count"),
        ),
        "removed_triple_source_count": first_non_none(
            curation_metadata.get("removed_triple_source_count"),
            rehydration_metadata.get("removed_triple_source_count"),
        ),
        "semantic_invalid_endpoint_triple_count": (
            first_non_none(
                curation_metadata.get(
                    "removed_invalid_endpoint_triple_count"
                ),
                rehydration_metadata.get(
                    "removed_invalid_endpoint_triple_count"
                ),
                default=0,
            )
        ),

        "entity_tp": entity_metrics.get("true_positive"),
        "entity_fp": entity_metrics.get("false_positive"),
        "entity_fn": entity_metrics.get("false_negative"),
        "entity_precision": entity_metrics.get("precision"),
        "entity_recall": entity_metrics.get("recall"),
        "entity_f1": entity_metrics.get("f1"),
        "gold_entity_count": entity_metrics.get("gold_entity_count"),
        "predicted_entity_count": entity_metrics.get("predicted_entity_count"),
        "unique_resolved_predicted_entity_count": entity_metrics.get(
            "unique_resolved_predicted_entity_count"
        ),
        "unique_unresolved_entity_count": entity_metrics.get(
            "unique_unresolved_entity_count"
        ),
        "unique_matched_entity_count": entity_metrics.get(
            "unique_matched_entity_count"
        ),

        "triple_tp": triple_metrics.get("true_positive"),
        "triple_fp": triple_metrics.get("false_positive"),
        "triple_fn": triple_metrics.get("false_negative"),
        "triple_precision": triple_metrics.get("precision"),
        "triple_recall": triple_metrics.get("recall"),
        "triple_f1": triple_metrics.get("f1"),
        "relation_micro_precision": triple_metrics.get("precision"),
        "relation_micro_recall": triple_metrics.get("recall"),
        "relation_micro_f1": first_non_none(
            overall.get("triple_f1_micro"),
            triple_metrics.get("f1"),
        ),
        "relation_macro_precision": triple_metrics.get("macro_precision"),
        "relation_macro_recall": triple_metrics.get("macro_recall"),
        "relation_macro_f1": first_non_none(
            overall.get("relation_f1_macro"),
            triple_metrics.get("macro_f1"),
        ),
        "relation_type_count": triple_metrics.get("relation_type_count"),
        "gold_triple_count": triple_metrics.get("gold_triple_count"),
        "predicted_triple_count": triple_metrics.get("predicted_triple_count"),
        "unique_resolved_predicted_triple_count": triple_metrics.get(
            "unique_resolved_predicted_triple_count"
        ),
        "gold_unmatched_count": gold_unmatched_count,
        "gold_unmatched_rate": gold_unmatched_rate,
        "gold_unmatched_metric_source": unmatched_source,
        "macro_f1_entity_triple": overall.get("macro_f1_entity_triple"),

        "h3_protocol": h3_summary.get("protocol"),
        "h3_evaluator_version": first_non_none(
            h3_summary.get("evaluator_version"),
            h3_summary.get("version"),
        ),
        "h3_scoring_complete": bool(
            h3_summary
            and h3_combined.get("total_assertions") is not None
            and h3_combined.get("hallucination_rate") is not None
        ),
        "h3_input_patent_count": h3_summary.get("input_patent_count"),
        "h3_entity_total_assertions": h3_entity.get("total_assertions"),
        "h3_entity_supported_assertions": h3_entity.get("supported_assertions"),
        "h3_entity_unsupported_assertions": h3_entity.get("unsupported_assertions"),
        "h3_entity_hallucination_rate": h3_entity.get("hallucination_rate"),
        "h3_relation_total_assertions": h3_relation.get("total_assertions"),
        "h3_relation_supported_assertions": h3_relation.get("supported_assertions"),
        "h3_relation_unsupported_assertions": h3_relation.get("unsupported_assertions"),
        "h3_relation_hallucination_rate": h3_relation.get("hallucination_rate"),
        "h3_combined_total_assertions": h3_combined.get("total_assertions"),
        "h3_combined_supported_assertions": h3_combined.get("supported_assertions"),
        "h3_combined_unsupported_assertions": h3_combined.get("unsupported_assertions"),
        "h3_combined_hallucination_rate": h3_combined.get("hallucination_rate"),
        "h3_summary_path": str(h3_path) if h3_path.exists() else None,

        "valid_curation_json": first_non_none(
            run_summary.get("valid_curation_json"),
            curation_metadata.get("valid_json"),
        ),
        "curation_parse_error": first_non_none(
            run_summary.get("parse_error"),
            curation_metadata.get("parse_error"),
        ),
        "discovery_valid_json": discovery_valid_json,
        "discovery_parse_error_count": discovery_parse_error_count,

        "discovery_runtime_seconds": discovery_runtime,
        "curation_runtime_seconds": curation_runtime,
        "pipeline_runtime_seconds": pipeline_runtime,

        "final_ontology_path": str(
            recovery_paths["ontology"] if eligible
            else run_dir / "final_ontology" / "ontology_output.json"
        ),
        "scoring_summary_path": str(scoring_path) if scoring_path.exists() else None,
        "rehydration_metadata_path": str(
            recovery_paths["rehydration"] if eligible
            else run_dir / "final_ontology" / "rehydration_metadata.json"
        ),
        "ontology_output_hash": curation_metadata.get("ontology_output_hash"),
    }

    run_warning_count = sum(
        1 for warning in warnings if warning.get("run_id") == run_id
    )
    row["artifact_warning_count"] = run_warning_count

    is_scored = bool(scoring_summary)
    return row, is_scored


def numeric_summary(rows: list[dict[str, Any]], column: str) -> dict[str, Any]:
    values = [safe_float(row.get(column)) for row in rows]
    cleaned = [value for value in values if value is not None]
    if not cleaned:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "sample_standard_deviation": None,
        }

    return {
        "count": len(cleaned),
        "mean": round(statistics.mean(cleaned), 6),
        "median": round(statistics.median(cleaned), 6),
        "min": round(min(cleaned), 6),
        "max": round(max(cleaned), 6),
        "sample_standard_deviation": (
            round(statistics.stdev(cleaned), 6) if len(cleaned) > 1 else 0.0
        ),
    }


def build_model_summaries(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped_rows: dict[
        str,
        list[dict[str, Any]],
    ] = {}

    for row in rows:
        provider = str(
            row.get("provider") or "unknown"
        )

        model = str(
            row.get("model") or ""
        )

        group_key = (
            provider,
            model,
        )

        grouped_rows.setdefault(
            group_key,
            [],
        ).append(row)

    summaries: dict[str, Any] = {}

    for (provider, model), model_rows in sorted(
        grouped_rows.items()
    ):
        summary_key = (
            f"{provider}:{model}"
        )

        summaries[summary_key] = {
            "run_count": len(model_rows),

            "entity_precision": numeric_summary(
                model_rows,
                "entity_precision",
            ),
            "entity_recall": numeric_summary(
                model_rows,
                "entity_recall",
            ),
            "entity_f1": numeric_summary(
                model_rows,
                "entity_f1",
            ),

            "triple_precision": numeric_summary(
                model_rows,
                "triple_precision",
            ),
            "triple_recall": numeric_summary(
                model_rows,
                "triple_recall",
            ),
            "triple_f1": numeric_summary(
                model_rows,
                "triple_f1",
            ),

            "gold_unmatched_rate": numeric_summary(
                model_rows,
                "gold_unmatched_rate",
            ),

            "final_entity_count": numeric_summary(
                model_rows,
                "final_entity_count",
            ),
            "final_triple_count": numeric_summary(
                model_rows,
                "final_triple_count",
            ),

            "discovery_invalid_endpoint_triple_count": (
                numeric_summary(
                    model_rows,
                    (
                        "discovery_invalid_endpoint_"
                        "triple_count"
                    ),
                )
            ),
            "discovery_invalid_endpoint_triple_rate": (
                numeric_summary(
                    model_rows,
                    (
                        "discovery_invalid_endpoint_"
                        "triple_rate"
                    ),
                )
            ),
            "semantic_invalid_endpoint_triple_count": (
                numeric_summary(
                    model_rows,
                    (
                        "semantic_invalid_endpoint_"
                        "triple_count"
                    ),
                )
            ),

            "pipeline_runtime_seconds": numeric_summary(
                model_rows,
                "pipeline_runtime_seconds",
            ),
        }

    return summaries

def build_aggregate_summary(
    *,
    experiment_root: Path,
    rows: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    skipped_unscored: int,
) -> dict[str, Any]:
    return {
        "aggregator_version": AGGREGATOR_VERSION,
        "experiment_root": str(experiment_root),
        "run_count": len(rows),
        "scored_run_count": sum(bool(row.get("scoring_complete")) for row in rows),
        "unscored_run_count": sum(
            not bool(row.get("scoring_complete")) for row in rows
        ),
        "skipped_unscored_run_count": skipped_unscored,
        "warning_count": len(warnings),
        "providers": sorted(
            {
                str(row.get("provider"))
                for row in rows
                if row.get("provider")
            }
        ),
        "models": dict(Counter(str(row.get("model") or "") for row in rows)),
        "model_summaries": build_model_summaries(
            rows
        ),
        "experiments": dict(
            Counter(str(row.get("experiment_name") or "") for row in rows)
        ),
        "metric_summaries": {
            "entity_f1": numeric_summary(rows, "entity_f1"),
            "relation_micro_f1": numeric_summary(rows, "relation_micro_f1"),
            "relation_macro_f1": numeric_summary(rows, "relation_macro_f1"),
            "h3_combined_hallucination_rate": numeric_summary(
                rows, "h3_combined_hallucination_rate"
            ),
            "legacy_macro_f1_entity_triple": numeric_summary(
                rows, "macro_f1_entity_triple"
            ),
            "gold_unmatched_rate": numeric_summary(rows, "gold_unmatched_rate"),
            "final_entity_count": numeric_summary(rows, "final_entity_count"),
            "final_triple_count": numeric_summary(rows, "final_triple_count"),
            "pipeline_runtime_seconds": numeric_summary(
                rows, "pipeline_runtime_seconds"
            ),
            "discovery_invalid_endpoint_triple_count": (
                numeric_summary(
                    rows,
                    "discovery_invalid_endpoint_triple_count",
                )
            ),

            "discovery_invalid_endpoint_triple_rate": (
                numeric_summary(
                    rows,
                    "discovery_invalid_endpoint_triple_rate",
                )
            ),

            "semantic_invalid_endpoint_triple_count": (
                numeric_summary(
                    rows,
                    "semantic_invalid_endpoint_triple_count",
                )
            ),
        },
        "terminology_note": (
            "Legacy scorer hallucination_count/rate fields are treated only as "
            "gold-standard unmatched metrics. H3 hallucination metrics come only "
            "from hallucination_scoring_v2_0/hallucination_summary.json using the "
            "frozen deterministic source-grounding protocol. v1.1 adjudication "
            "outputs are intentionally ignored."
        ),
    }


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "--write-parquet requires pandas and a parquet engine such as pyarrow."
        ) from exc

    dataframe = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    try:
        dataframe.to_parquet(path, index=False)
    except Exception as exc:  # pandas raises engine-specific exceptions
        raise RuntimeError(
            "Unable to write parquet. Install pyarrow or fastparquet."
        ) from exc


def main() -> int:
    args = parse_args()
    experiment_root = Path(args.experiment_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not experiment_root.exists() or not experiment_root.is_dir():
        print(
            f"ERROR: experiment root is not a directory: {experiment_root}",
            file=sys.stderr,
        )
        return 2

    run_summary_paths = discover_run_summaries(experiment_root)
    if args.exclude_recovered:
        run_summary_paths = [path for path in run_summary_paths
                              if not recovery_artifacts(path.parent)[0]]
    if not run_summary_paths:
        print(
            f"ERROR: no eligible run directories found under {experiment_root}",
            file=sys.stderr,
        )
        return 2

    warnings: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    skipped_unscored = 0

    for run_summary_path in run_summary_paths:
        row, is_scored = build_run_row(run_summary_path, warnings)
        if not is_scored and not args.include_unscored:
            skipped_unscored += 1
            continue
        rows.append(row)

    # Stable ordering supports reproducible diffs and analysis.
    rows.sort(
        key=lambda row: (
            str(row.get("experiment_name") or ""),
            str(row.get("model") or ""),
            safe_int(row.get("sample_size")) or -1,
            safe_int(row.get("sample_seed")) or -1,
            str(row.get("created_at_utc") or ""),
            str(row.get("run_label") or ""),
        )
    )

    results_path = (
        out_dir / "experiment_results.csv"
    )

    model_results_path = (
        out_dir / "experiment_results_by_model.csv"
    )

    summary_path = (
        out_dir / "aggregate_summary.json"
    )

    warnings_path = (
        out_dir / "aggregation_warnings.csv"
    )

    write_csv(results_path, rows, RESULT_COLUMNS)

    model_summary_rows = (
        build_model_summary_rows(
            rows
        )
    )

    write_csv(
        model_results_path,
        model_summary_rows,
        MODEL_SUMMARY_COLUMNS,
    )

    write_csv(warnings_path, warnings, WARNING_COLUMNS)

    aggregate_summary = build_aggregate_summary(
        experiment_root=experiment_root,
        rows=rows,
        warnings=warnings,
        skipped_unscored=skipped_unscored,
    )
    write_json(summary_path, aggregate_summary)

    if args.write_parquet:
        write_parquet(out_dir / "experiment_results.parquet", rows)

    print("Experiment aggregation complete")
    print("--------------------------------")
    print(f"Discovered runs:       {len(run_summary_paths)}")
    print(f"Rows written:          {len(rows)}")
    print(f"Skipped unscored:      {skipped_unscored}")
    print(f"Warnings:              {len(warnings)}")
    print(f"Results CSV:           {results_path}")
    print(f"Results by model:      {model_results_path}")
    print(f"Aggregate summary:     {summary_path}")
    print(f"Warnings CSV:          {warnings_path}")
    if args.write_parquet:
        print(f"Results Parquet:       {out_dir / 'experiment_results.parquet'}")

    if args.strict and warnings:
        print(
            "ERROR: strict mode enabled and aggregation warnings were produced.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
