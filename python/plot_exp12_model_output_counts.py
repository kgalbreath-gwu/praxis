#!/usr/bin/env python3
"""Plot mean final entity and relation counts by model for Experiment 12.

The script recursively reads ``run_summary.json`` files below the supplied
Experiment 12 directory. Each run contributes its final entity and triple
counts, so the plotted bars are averages across completed runs for that model.

Example:
    python plot_exp12_model_output_counts.py \
        /path/to/exp12_domain_adaptive_v_generic/seed42

Optional output path:
    python plot_exp12_model_output_counts.py /path/to/seed42 \
        --output exp12_average_counts.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


EXPERIMENT_NAME = "exp12_domain_adaptive_v_generic"


def load_run_summaries(results_dir: Path) -> pd.DataFrame:
    """Load valid Experiment 12 run summaries found under ``results_dir``."""
    rows: list[dict[str, object]] = []
    summary_paths = sorted(results_dir.rglob("run_summary.json"))

    if not summary_paths:
        raise FileNotFoundError(
            f"No run_summary.json files found under: {results_dir}"
        )

    for summary_path in summary_paths:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Skipping unreadable summary {summary_path}: {exc}")
            continue

        if summary.get("experiment_name") != EXPERIMENT_NAME:
            continue

        model = summary.get("model")
        entity_count = summary.get("final_entity_count")
        relation_count = summary.get("final_triple_count")
        if model is None or entity_count is None or relation_count is None:
            print(f"Skipping incomplete summary: {summary_path}")
            continue

        rows.append(
            {
                "model": str(model),
                "entities": int(entity_count),
                "relations": int(relation_count),
                "run_summary": str(summary_path),
            }
        )

    if not rows:
        raise ValueError(
            f"No valid {EXPERIMENT_NAME} run summaries found under: "
            f"{results_dir}"
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a Seaborn bar chart of mean final entities and relation "
            "triples per model for Experiment 12."
        )
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Experiment 12 results directory to search recursively",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path (default: exp12_average_entities_relations.png)",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        parser.error(f"Results directory does not exist: {results_dir}")

    runs = load_run_summaries(results_dir)
    averages = (
        runs.groupby("model", as_index=False)
        .agg(
            entities=("entities", "mean"),
            relations=("relations", "mean"),
            runs=("run_summary", "count"),
        )
        .sort_values("model")
    )

    print("Mean final counts by model:")
    print(averages.to_string(index=False, formatters={
        "entities": "{:.1f}".format,
        "relations": "{:.1f}".format,
    }))

    plot_data = averages.melt(
        id_vars=["model", "runs"],
        value_vars=["entities", "relations"],
        var_name="output_type",
        value_name="mean_count",
    )
    plot_data["output_type"] = plot_data["output_type"].map(
        {"entities": "Entities", "relations": "Relations (triples)"}
    )

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=plot_data,
        x="model",
        y="mean_count",
        hue="output_type",
        hue_order=["Entities", "Relations (triples)"],
        errorbar=None,
        ax=ax,
    )

    ax.set_title("Experiment 12: Average Ontology Output by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean count per run")
    ax.legend(title="Output type")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()

    output_path = args.output or Path("exp12_average_entities_relations.png")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved chart to: {output_path}")


if __name__ == "__main__":
    main()
