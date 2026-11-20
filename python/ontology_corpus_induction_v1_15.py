#!/usr/bin/env python3
"""
ontology_corpus_induction_v1_15.py

Corpus-level ontology induction with deterministic provenance preservation.

Pipeline stages:
  1. Select patents deterministically.
  2. Split the corpus into discovery batches.
  3. Perform entity and relationship discovery per batch.
  4. Consolidate discovery outputs deterministically.
  5. Build a compact semantic-refinement representation.
  6. Refine entities and relationships using an LLM.
  7. Rehydrate the refined ontology with deterministic provenance.
  8. Write final ontology, metadata, diagnostics, and scoring inputs.

The final ontology is written to:
    final_ontology/ontology_output.json

This script does not score directly in v1. Scoring can be run using
score_ontology_output.py against final_ontology/ontology_output.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Callable, Optional

from experiment_notifications import ExperimentNotifications, validate_options
from provider_batch_v1_13 import BatchExecutor, ordered_map, atomic_json

_BATCH_EXECUTOR = None

def _execution_map(fn, items):
    return ordered_map(fn, items, _BATCH_EXECUTOR)


def _build_provider_batch_resume_args(args: argparse.Namespace, prior_config: dict[str, Any]) -> argparse.Namespace:
    """Build the legacy manifest view while retaining current runtime arguments."""
    compatible = argparse.Namespace(**vars(args))
    if hasattr(compatible, "curation_entity_partition_size"):
        delattr(compatible, "curation_entity_partition_size")
    # BatchExecutor's v1.13 equality check compares every CLI default, including
    # flags not printed in the run log. Reconstruct its old configuration view
    # from the persisted manifest; keep live `args` unchanged for execution.
    # Resume-critical model/prompt/corpus checks still run in the pipeline, and
    # the batch layer still verifies frozen prompt/gold snapshots and file hashes.
    for field, value in prior_config.items():
        if field != "file_hashes":
            setattr(compatible, field, value)
    return compatible

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIStatusError as OpenAIAPIStatusError,
    APIConnectionError as OpenAIAPIConnectionError,
    APITimeoutError as OpenAIAPITimeoutError,
)
from anthropic import (
    Anthropic,
    APIStatusError as AnthropicAPIStatusError,
)
from google import genai
from google.genai import types
from google.genai.errors import (
    ClientError as GoogleClientError,
    ServerError as GoogleServerError,
)
from psycopg import logger

from config import PROJECT_ROOT, ONTOLOGY_VERSION, ONTOLOGY_PROMPTS_ROOT


# =========================================================
# Environment
# =========================================================

load_dotenv(PROJECT_ROOT / ".env")

MAX_PROVIDER_RETRIES = 5
INITIAL_RETRY_DELAY_SECONDS = 5
MAX_RETRY_DELAY_SECONDS = 60

PROMPT_CONDITIONS = {
    "domain_adaptive": {
        "entity_prompt_version": "v4.2_entity_discovery",
        "relationship_prompt_version": "v4.4_relation_discovery",
        "curation_prompt_version": "v3_corpus_curation",
    },
    "generic": {
        "entity_prompt_version": "v4.2-G_entity_discovery",
        "relationship_prompt_version": "v4.4-G_relation_discovery",
        "curation_prompt_version": "v3-G_corpus_curation",
    },
}

GOOGLE_DAILY_QUOTA_EXIT_CODE = 75

# =========================================================
# Generic helpers
# =========================================================

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def now_label() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def sha256_file(path: Path) -> str:
    """
    Compute the SHA-256 hash of a file.
    """

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return sha256_text(canonical)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    if _BATCH_EXECUTOR is not None:
        atomic_json(path, payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    return path.read_text(encoding="utf-8").strip()


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def copytree_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

def normalize_name(value: Any) -> str:
    """
    Normalize entity/relation names for summary statistics.

    This does not alter ontology output. It is only used for diagnostics.
    """
    if value is None:
        return ""

    text = str(value).strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def safe_label(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")

def load_frozen_patent_selection(selection_file: Path) -> dict:
    """
    Load and validate an existing corpus_selection.json file.
    """

    if not selection_file.exists():
        raise FileNotFoundError(
            f"Patent selection file not found: {selection_file}"
        )

    with selection_file.open("r", encoding="utf-8") as f:
        selection = json.load(f)

    required_fields = [
        "selected_patents",
        "patent_batches",
    ]

    missing = [
        field
        for field in required_fields
        if field not in selection
    ]

    if missing:
        raise ValueError(
            f"Patent selection file is missing required fields: {missing}"
        )

    if not selection["selected_patents"]:
        raise ValueError(
            "Patent selection file contains no selected patents."
        )

    if not selection["patent_batches"]:
        raise ValueError(
            "Patent selection file contains no patent batches."
        )
    
    logger.info(
        "Loaded frozen patent selection: %d patents across %d batches.",
        len(selection["selected_patents"]),
        len(selection["patent_batches"]),
    )

    return selection

def validate_resume_configuration(
    *,
    corpus_selection: dict[str, Any],
    args: argparse.Namespace,
    entity_prompt_version: str,
    relationship_prompt_version: str,
    curation_prompt_version: str,
) -> None:
    """
    Ensure a resumed run is using the same experimental
    configuration as the original interrupted run.

    Resume is allowed only when configuration values that
    could change model behavior or corpus construction match
    the values stored in corpus_selection.json.
    """

    expected_values = {
        "model": args.model,
        "reasoning_effort": (
            args.reasoning_effort
            if args.provider == "openai"
            else None
        ),
        "prompt_condition": args.prompt_condition,
        "entity_prompt_version": entity_prompt_version,
        "relationship_prompt_version": (
            relationship_prompt_version
        ),
        "curation_prompt_version": (
            curation_prompt_version
        ),
        "batch_size": args.batch_size,
        "claims_to_use": args.claims_to_use,
        "chunks_to_use": args.chunks_to_use,
        "extraction_version": EXTRACTION_VERSION,
    }

    mismatches = []

    for field, current_value in expected_values.items():
        stored_value = corpus_selection.get(field)

        if stored_value != current_value:
            # v1.15 changes corpus-level curation only. Discovery, corpus
            # construction, and discovery prompts are unchanged, so prior
            # frozen selections and discovery checkpoints remain resumable.
            if (
                field == "extraction_version"
                and stored_value in {
                    "ontology_corpus_induction_v1_9",
                    "ontology_corpus_induction_v1_10",
                    "ontology_corpus_induction_v1_11",
                    "ontology_corpus_induction_v1_13",
                    "ontology_corpus_induction_v1_14",
                }
                and current_value == "ontology_corpus_induction_v1_15"
            ):
                print(
                    f"Resume compatibility: accepting {stored_value} frozen corpus "
                    "and discovery checkpoints; v1.15 changes curation only."
                )
                continue
            mismatches.append(
                (
                    field,
                    stored_value,
                    current_value,
                )
            )

    if mismatches:
        lines = [
            "Resume configuration does not match "
            "the interrupted run:",
        ]

        for (
            field,
            stored_value,
            current_value,
        ) in mismatches:
            lines.append(
                f"  {field}: "
                f"stored={stored_value!r}, "
                f"current={current_value!r}"
            )

        raise RuntimeError(
            "\n".join(lines)
        )

    print(
        "Validated resume configuration: "
        "current settings match interrupted run."
    )

def validate_resume_run_directory(
    resume_run_dir: Path,
) -> Path:
    """
    Validate an existing corpus-run directory for resume.

    Returns the normalized absolute path when valid.
    """

    output_dir = (
        resume_run_dir
        .expanduser()
        .resolve()
    )

    if not output_dir.exists():
        raise FileNotFoundError(
            "Resume run directory does not exist: "
            f"{output_dir}"
        )

    if not output_dir.is_dir():
        raise NotADirectoryError(
            "Resume run path is not a directory: "
            f"{output_dir}"
        )

    corpus_selection_path = (
        output_dir
        / "corpus_selection.json"
    )

    if not corpus_selection_path.exists():
        raise FileNotFoundError(
            "Resume run directory does not contain "
            "corpus_selection.json: "
            f"{output_dir}"
        )

    return output_dir

def validate_frozen_patent_selection(
    patent_data_root: Path,
    selected_patents: list[str],
    patent_batches: list[list[str]],
) -> None:
    """
    Ensure every frozen patent exists and every batch is internally
    consistent before starting the experiment.
    """

    # -----------------------------
    # Validate patent files exist
    # -----------------------------
    missing = []

    for patent_id in selected_patents:
        patent_file = patent_data_root / patent_id / "source.json"

        if not patent_file.exists():
            missing.append(str(patent_file))

    if missing:
        raise FileNotFoundError(
            "Missing patent files:\n"
            + "\n".join(missing)
        )

    # -----------------------------
    # Validate batches contain
    # exactly the selected patents
    # -----------------------------
    flattened = [
        patent
        for batch in patent_batches
        for patent in batch
    ]

    if flattened != selected_patents:
        raise ValueError(
            "Frozen patent batches do not exactly match "
            "selected_patents ordering."
        )

    print(
        f"Validated frozen corpus "
        f"({len(selected_patents)} patents, "
        f"{len(patent_batches)} batches)."
    )

def validate_relation_endpoints(
    *,
    entities: list[dict[str, Any]],
    triples: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    """
    Ensure every relationship endpoint exactly matches a discovered entity name.
    """
    entity_names = {
        str(entity.get("name", "")).strip()
        for entity in entities
        if str(entity.get("name", "")).strip()
    }

    valid_triples: list[dict[str, Any]] = []

    removed_invalid_endpoint_triples: list[
        dict[str, Any]
    ] = []

    for triple in triples:

        subject = str(
            triple.get("subject", "")
        ).strip()

        object_name = str(
            triple.get("object", "")
        ).strip()

        missing_subject = (
            subject not in entity_names
        )

        missing_object = (
            object_name not in entity_names
        )

        if missing_subject or missing_object:

            removed_invalid_endpoint_triples.append(
                {
                    **triple,
                    "missing_subject": (
                        missing_subject
                    ),
                    "missing_object": (
                        missing_object
                    ),
                    "removal_reason":
                        "endpoint_not_in_entity_inventory",
                }
            )

            continue

        valid_triples.append(
            triple
        )

    validation_metadata = {
        "removed_invalid_endpoint_triple_count": len(
            removed_invalid_endpoint_triples
        ),
        "removed_invalid_endpoint_triples": removed_invalid_endpoint_triples,
    }

    return (
        valid_triples,
        validation_metadata,
    )

def deduplicate_evidence_items(
    evidence_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Deduplicate evidence deterministically while preserving
    the complete evidence dictionaries.
    """

    evidence_by_key: dict[str, dict[str, Any]] = {}

    for item in evidence_items:
        if not isinstance(item, dict):
            continue

        patent_id = str(
            item.get("patent_id", "")
        ).strip()

        text = str(
            item.get("text", "")
        ).strip()

        if not patent_id and not text:
            continue

        key = json.dumps(
            item,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        evidence_by_key.setdefault(
            key,
            dict(item),
        )

    return [
        evidence_by_key[key]
        for key in sorted(evidence_by_key)
    ]

def merge_relationship_discovery_triples(
    triple_groups: list[
        list[dict[str, Any]]
    ],
) -> list[dict[str, Any]]:
    """
    Deterministically merge and deduplicate triples
    returned by multiple relationship-discovery calls.

    Triple identity is based on normalized
    subject-relation-object.
    """

    triple_by_key: dict[
        tuple[str, str, str],
        dict[str, Any],
    ] = {}

    for triple_group in triple_groups:

        if not isinstance(
            triple_group,
            list,
        ):
            continue

        for triple in triple_group:

            if not isinstance(
                triple,
                dict,
            ):
                continue

            subject = str(
                triple.get(
                    "subject",
                    "",
                )
            ).strip()

            relation = str(
                triple.get(
                    "relation",
                    "",
                )
            ).strip()

            object_name = str(
                triple.get(
                    "object",
                    "",
                )
            ).strip()

            if not (
                subject
                and relation
                and object_name
            ):
                continue

            key = (
                normalize_entity_key(
                    subject
                ),
                normalize_relation_key(
                    relation
                ),
                normalize_entity_key(
                    object_name
                ),
            )

            if key not in triple_by_key:
                triple_by_key[key] = {
                    **triple,
                    "subject": subject,
                    "relation": relation,
                    "object": object_name,
                    "supporting_patents": (
                        merge_string_values(
                            triple.get(
                                "supporting_patents",
                                [],
                            )
                        )
                    ),
                    "evidence": (
                        merge_evidence_items(
                            [
                                triple.get(
                                    "evidence",
                                    [],
                                )
                            ]
                        )
                    ),
                }

                triple_by_key[key][
                    "evidence_count"
                ] = len(
                    triple_by_key[
                        key
                    ].get(
                        "evidence",
                        [],
                    )
                )

                continue

            existing = (
                triple_by_key[key]
            )

            existing[
                "supporting_patents"
            ] = merge_string_values(
                list(
                    existing.get(
                        "supporting_patents",
                        [],
                    )
                )
                + list(
                    triple.get(
                        "supporting_patents",
                        [],
                    )
                )
            )

            existing[
                "evidence"
            ] = merge_evidence_items(
                [
                    existing.get(
                        "evidence",
                        [],
                    ),
                    triple.get(
                        "evidence",
                        [],
                    ),
                ]
            )

            existing[
                "evidence_count"
            ] = len(
                existing.get(
                    "evidence",
                    [],
                )
            )

    return sorted(
        triple_by_key.values(),
        key=lambda triple: (
            normalize_entity_key(
                triple.get(
                    "subject",
                    "",
                )
            ),
            normalize_relation_key(
                triple.get(
                    "relation",
                    "",
                )
            ),
            normalize_entity_key(
                triple.get(
                    "object",
                    "",
                )
            ),
        ),
    )

def run_relationship_discovery_pass(
    *,
    provider: str,
    client: Any,
    model: str,
    batch_id: str,
    pass_index: int,
    batch_input: dict[str, Any],
    entities: list[dict[str, Any]],
    prompt_condition: str,
    target_subject: str,
    discovery_dir: Path,
    relation_system_prompt: str,
    relation_max_output_tokens: int,
    max_relationships_per_subject: int,
) -> dict[str, Any]:
    """
    Execute relationship discovery for a single ontology
    subject.

    The supplied target_subject is the only permitted
    triple subject.

    The complete entity inventory remains available for
    valid object selection.
    """

    pass_id = (
        f"{batch_id}_relation_"
        f"pass_{pass_index:03d}"
    )

    relation_user_prompt = (
        build_relation_discovery_user_prompt(
            batch_input=batch_input,
            entities=entities,
            prompt_condition=prompt_condition,
            target_subject=(
                target_subject
            ),
        )
    )

    started_at = utcnow()
    perf_started = time.perf_counter()

    try:
        (
            valid_json,
            parsed_payload,
            raw_text,
            parse_error,
        ) = call_model_json(
            provider=provider,
            client=client,
            model=model,
            system_prompt=(
                relation_system_prompt
            ),
            user_prompt=(
                relation_user_prompt
            ),
            response_schema=(
                build_relation_discovery_response_schema(
                    pass_id,
                    target_subject=target_subject,
                    max_relationships=max_relationships_per_subject
                )
            ),
            max_output_tokens=(
                relation_max_output_tokens
            ),
            stage_name=(
                f"Relationship discovery for "
                f"{batch_id} pass {pass_index}"
            ),
        )

    except IncompleteModelResponseError as exc:
        incomplete_path = (
            discovery_dir
            / (
                f"{pass_id}_"
                "incomplete_raw_output.txt"
            )
        )

        incomplete_path.write_text(
            exc.raw_text,
            encoding="utf-8",
        )

        print(
            "Saved incomplete relationship "
            f"pass output: {incomplete_path}"
        )

        raise

    elapsed_seconds = (
        time.perf_counter()
        - perf_started
    )

    finished_at = utcnow()

    if not valid_json:
        failed_path = (
            discovery_dir
            / (
                f"{pass_id}_"
                "invalid_raw_output.json"
            )
        )

        write_json(
            failed_path,
            {
                "raw_response": raw_text,
                "valid_json": valid_json,
                "parse_error": parse_error,
            },
        )

        raise RuntimeError(
            "Relationship discovery failed "
            f"for {pass_id}: "
            f"{parse_error or 'invalid JSON'}"
        )

    if not isinstance(
        parsed_payload,
        dict,
    ):
        raise RuntimeError(
            "Relationship discovery returned "
            f"no parsed payload for {pass_id}."
        )

    triples = parsed_payload.get(
        "triples",
        [],
    )

    if not isinstance(
        triples,
        list,
    ):
        raise RuntimeError(
            "Relationship discovery returned "
            f"an invalid triples collection "
            f"for {pass_id}."
        )

    pass_output_path = (
        discovery_dir
        / f"{pass_id}_raw_output.json"
    )

    pass_output_payload = {
        "pass_id": pass_id,
        "pass_index": pass_index,
        "target_subject": target_subject,

        "triples": triples,

        "triple_count": len(
            triples
        ),

        "raw_response": raw_text,

        "valid_json": valid_json,

        "parse_error": parse_error,

        "prompt_hash": sha256_text(
            relation_user_prompt
        ),

        "started_at_utc": (
            started_at.isoformat()
        ),

        "finished_at_utc": (
            finished_at.isoformat()
        ),

        "model_elapsed_seconds": round(
            elapsed_seconds,
            6,
        ),
    }

    write_json(
        pass_output_path,
        pass_output_payload,
    )

    print(
        "    checkpoint: "
        f"{pass_output_path.name}"
    )

    return {
        "pass_id": pass_id,
        "pass_index": pass_index,
        "target_subject": target_subject,
        "triples": triples,
        "triple_count": len(
            triples
        ),
        "raw_text": raw_text,
        "valid_json": valid_json,
        "parse_error": parse_error,
        "prompt_hash": sha256_text(
            relation_user_prompt
        ),
        "started_at_utc": (
            started_at.isoformat()
        ),
        "finished_at_utc": (
            finished_at.isoformat()
        ),
        "model_elapsed_seconds": round(
            elapsed_seconds,
            6,
        ),
        "raw_output_path": str(
            pass_output_path
        ),
    }

def run_relationship_discovery(
    *,
    provider: str,
    client: Any,
    model: str,
    batch_id: str,
    batch_input: dict[str, Any],
    prompt_condition: str,
    entities: list[dict[str, Any]],
    discovery_dir: Path,
    relation_system_prompt: str,
    relation_max_output_tokens: int,
    relationship_subject_batch_size: Optional[int],
    max_relationships_per_subject: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    """
    Execute relationship discovery for one discovery
    ontology.

    When relationship_subject_batch_size is None,
    relationship discovery is performed in a single
    pass using all discovered entities as candidate
    subjects.

    When relationship_subject_batch_size is provided,
    candidate subjects are partitioned across multiple
    passes. The full entity inventory remains available
    as candidate objects in every pass.

    Triples returned by all passes are deterministically
    merged and deduplicated before being returned.
    """

    relationship_perf_started = (
        time.perf_counter()
    )

    # -------------------------------------------------
    # Build the ordered candidate-subject inventory.
    # -------------------------------------------------

    entity_names = [
        str(
            entity.get(
                "name",
                "",
            )
        ).strip()
        for entity in entities
        if str(
            entity.get(
                "name",
                "",
            )
        ).strip()
    ]

    # -------------------------------------------------
    # Determine relationship-discovery partitions.
    #
    # None means preserve the original v1.4 behavior:
    # one relationship-discovery call containing all
    # entities as candidate subjects.
    # -------------------------------------------------

    relationship_pass_count = len(
        entity_names
    )

    print(
        f"  Relationship subject passes: "
        f"{relationship_pass_count}"
    )

    # -------------------------------------------------
    # Execute each relationship-discovery pass.
    # -------------------------------------------------

    pass_results: list[
        dict[str, Any]
    ] = []

    def _execute_item(_item):
        (pass_index, target_subject) = _item
        print(
            f"  Relationship pass "
            f"{pass_index}/"
            f"{relationship_pass_count}: "
            f"{target_subject}"
        )

        pass_id = (
            f"{batch_id}_relation_"
            f"pass_{pass_index:03d}"
        )

        pass_output_path = (
            discovery_dir
            / f"{pass_id}_raw_output.json"
        )

        if pass_output_path.exists():
            checkpoint_payload = load_json(
                pass_output_path
            )

            checkpoint_subject = str(
                checkpoint_payload.get(
                    "target_subject",
                    "",
                )
            ).strip()

            if checkpoint_subject != target_subject:
                raise RuntimeError(
                    "Relationship checkpoint subject "
                    "does not match the current "
                    "relationship pass. "
                    f"Expected {target_subject!r}, "
                    f"found {checkpoint_subject!r} "
                    f"in {pass_output_path}."
                )

            checkpoint_triples = (
                checkpoint_payload.get(
                    "triples",
                    [],
                )
            )

            if not isinstance(
                checkpoint_triples,
                list,
            ):
                raise RuntimeError(
                    "Relationship checkpoint contains "
                    "an invalid triples collection: "
                    f"{pass_output_path}"
                )

            pass_result = {
                "pass_id": (
                    checkpoint_payload.get(
                        "pass_id",
                        pass_id,
                    )
                ),
                "pass_index": (
                    checkpoint_payload.get(
                        "pass_index",
                        pass_index,
                    )
                ),
                "target_subject": (
                    checkpoint_subject
                ),
                "triples": (
                    checkpoint_triples
                ),
                "triple_count": len(
                    checkpoint_triples
                ),
                "raw_text": (
                    checkpoint_payload.get(
                        "raw_response",
                        "",
                    )
                ),
                "valid_json": (
                    checkpoint_payload.get(
                        "valid_json",
                        True,
                    )
                ),
                "parse_error": (
                    checkpoint_payload.get(
                        "parse_error"
                    )
                ),
                "prompt_hash": (
                    checkpoint_payload.get(
                        "prompt_hash"
                    )
                ),
                "started_at_utc": (
                    checkpoint_payload.get(
                        "started_at_utc"
                    )
                ),
                "finished_at_utc": (
                    checkpoint_payload.get(
                        "finished_at_utc"
                    )
                ),
                "model_elapsed_seconds": (
                    checkpoint_payload.get(
                        "model_elapsed_seconds",
                        0.0,
                    )
                ),
                "raw_output_path": str(
                    pass_output_path
                ),
            }

            print(
                "    resume: using completed "
                f"checkpoint {pass_output_path.name}"
            )

        else:

            pass_result = (
                run_relationship_discovery_pass(
                    provider=provider,
                    client=client,
                    model=model,
                    batch_id=batch_id,
                    pass_index=pass_index,
                    batch_input=batch_input,
                    entities=entities,
                    prompt_condition=prompt_condition,
                    target_subject=(
                        target_subject
                    ),
                    discovery_dir=(
                        discovery_dir
                    ),
                    relation_system_prompt=(
                        relation_system_prompt
                    ),
                    relation_max_output_tokens=(
                        relation_max_output_tokens
                    ),
                    max_relationships_per_subject=(
                        max_relationships_per_subject
                    ),
                )
            )

        print(
            f"    triples returned: "
            f"{pass_result['triple_count']}"
        )

        print(
            f"    pass elapsed: "
            f"{pass_result['model_elapsed_seconds']:.2f} "
            "seconds"
        )

        return pass_result

    pass_results = _execution_map(_execute_item, enumerate(entity_names, start=1))

    # -------------------------------------------------
    # Gather the triples from all passes.
    # -------------------------------------------------

    triple_groups = [
        result.get(
            "triples",
            [],
        )
        for result in pass_results
    ]

    raw_triple_count = sum(
        len(group)
        for group in triple_groups
    )

    # -------------------------------------------------
    # Deterministically merge and deduplicate triples.
    # -------------------------------------------------

    merged_triples = (
        merge_relationship_discovery_triples(
            triple_groups
        )
    )

    merged_triple_count = len(
        merged_triples
    )

    duplicate_triple_count = max(
        0,
        raw_triple_count
        - merged_triple_count,
    )

    duplicate_triple_rate = (
        duplicate_triple_count
        / raw_triple_count
        if raw_triple_count
        else 0.0
    )

    relationship_elapsed_seconds = (
        time.perf_counter()
        - relationship_perf_started
    )

    # -------------------------------------------------
    # Build compact pass metadata.
    #
    # Keep raw responses and parsed triples available
    # separately in pass_results. The compact metadata
    # is intended for run metadata and analysis.
    # -------------------------------------------------

    pass_metadata = [
        {
            "pass_id": (
                result.get(
                    "pass_id"
                )
            ),
            "pass_index": (
                result.get(
                    "pass_index"
                )
            ),
            "target_subject": (
                result.get(
                    "target_subject"
                )
            ),
            "triple_count": (
                result.get(
                    "triple_count",
                    0,
                )
            ),
            "prompt_hash": (
                result.get(
                    "prompt_hash"
                )
            ),
            "started_at_utc": (
                result.get(
                    "started_at_utc"
                )
            ),
            "finished_at_utc": (
                result.get(
                    "finished_at_utc"
                )
            ),
            "model_elapsed_seconds": (
                result.get(
                    "model_elapsed_seconds",
                    0.0,
                )
            ),
        }
        for result in pass_results
    ]

    relationship_metadata = {
        "relationship_decomposition": (
            len(entity_names) > 1
        ),
        "max_relationships_per_subject": 1,
        "entity_count": (
            len(entity_names)
        ),
        "pass_count": (
            relationship_pass_count
        ),
        "raw_triple_count": (
            raw_triple_count
        ),
        "merged_triple_count": (
            merged_triple_count
        ),
        "duplicate_triple_count": (
            duplicate_triple_count
        ),
        "duplicate_triple_rate": round(
            duplicate_triple_rate,
            6,
        ),
        "relationship_elapsed_seconds": round(
            relationship_elapsed_seconds,
            6,
        ),
        "passes": (
            pass_metadata
        ),
        "pass_results": (
            pass_results
        ),
    }

    print(
        f"  Relationship raw triples: "
        f"{raw_triple_count}"
    )

    print(
        f"  Relationship merged triples: "
        f"{merged_triple_count}"
    )

    print(
        f"  Relationship duplicates removed: "
        f"{duplicate_triple_count}"
    )

    return (
        merged_triples,
        relationship_metadata,
    )

def calculate_retry_delay(
    attempt: int,
) -> float:
    """
    Exponential backoff with a small random jitter.
    """

    delay = min(
        INITIAL_RETRY_DELAY_SECONDS
        * (2 ** (attempt - 1)),
        MAX_RETRY_DELAY_SECONDS,
    )

    delay += random.uniform(
        0,
        2,
    )

    return delay

def is_google_daily_quota_exhausted(
    exception: Exception,
) -> bool:
    """
    Returns True when Google Gemini reports that the
    per-model daily request quota has been exhausted.

    This is intentionally narrower than a generic HTTP 429
    check because other 429 errors may be short-lived and
    worth retrying normally.
    """

    if not isinstance(
        exception,
        GoogleClientError,
    ):
        return False

    exception_text = str(exception)

    return (
        "429" in exception_text
        and "RESOURCE_EXHAUSTED" in exception_text
        and "generate_requests_per_model_per_day" in exception_text
    )

def get_google_retry_delay_seconds(
    exception: Exception,
) -> Optional[int]:
    """
    Extract Google's provider-supplied retry delay, in seconds,
    from a Gemini API exception when available.

    Returns None if no retry delay can be found.
    """

    if not isinstance(
        exception,
        GoogleClientError,
    ):
        return None

    exception_text = str(exception)

    match = re.search(
        r"'retryDelay':\s*'(\d+)s'",
        exception_text,
    )

    if match is None:
        return None

    return int(match.group(1))

def format_retry_delay(
    retry_delay_seconds: Optional[int],
) -> str:
    """
    Format a retry delay for human-readable logging.
    """

    if retry_delay_seconds is None:
        return "not provided"

    retry_delay_minutes = retry_delay_seconds / 60

    return (
        f"{retry_delay_seconds} seconds "
        f"(~{retry_delay_minutes:.1f} minutes)"
    )

def is_retryable_provider_error(
    exception: Exception,
) -> bool:
    """
    Returns True when the provider returned a transient
    infrastructure error that is worth retrying.
    """

    #
    # OpenAI and OpenAI-compatible endpoints
    #

    # A long local generation should not be automatically restarted from scratch.
    if isinstance(
        exception,
        OpenAIAPITimeoutError,
    ):
        return False
    
    if isinstance(
        exception,
        OpenAIAPIConnectionError,
    ):
        return True
    
    if isinstance(
        exception,
        OpenAIAPIStatusError,
    ):
        return (
            exception.status_code >= 500
            or exception.status_code == 429
        )

    #
    # Anthropic
    #

    if isinstance(
        exception,
        AnthropicAPIStatusError,
    ):
        return (
            exception.status_code >= 500
            or exception.status_code == 429
            )

    #
    # Google
    #

    if isinstance(
        exception,
        GoogleServerError,
    ):
        return True

    return False

def resolve_prompt_condition(prompt_condition: str) -> dict[str, str]:
    try:
        return PROMPT_CONDITIONS[prompt_condition]
    except KeyError as exc:
        valid_conditions = ", ".join(sorted(PROMPT_CONDITIONS))
        raise ValueError(
            f"Unknown prompt condition: {prompt_condition!r}. "
            f"Valid conditions: {valid_conditions}"
        ) from exc

class GoogleDailyQuotaExhaustedError(
    RuntimeError
):
    """
    Raised when Gemini's per-model daily request quota
    has been exhausted.

    This condition should stop the current run cleanly
    rather than being handled as a short-lived provider
    retry.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_delay_seconds: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.retry_delay_seconds = retry_delay_seconds

def execute_with_retries(
    *,
    provider: str,
    stage_name: str,
    operation: Callable[[], Any],
) -> Any:

    for attempt in range(
        1,
        MAX_PROVIDER_RETRIES + 1,
    ):

        try:
            return operation()

        except Exception as exc:

            if is_google_daily_quota_exhausted(exc):
                retry_delay_seconds = (
                    get_google_retry_delay_seconds(exc)
                )

                raise GoogleDailyQuotaExhaustedError(
                    (
                        "Gemini daily request quota exhausted "
                        f"during {stage_name}."
                    ),
                    retry_delay_seconds=retry_delay_seconds,
                ) from exc

            if (
                not is_retryable_provider_error(exc)
                or attempt == MAX_PROVIDER_RETRIES
            ):
                raise

            delay = calculate_retry_delay(
                attempt
            )

            print(
                f"[{provider}] "
                f"{stage_name} "
                f"attempt {attempt} failed "
                f"({type(exc).__name__}). "
                f"Retrying in "
                f"{delay:.1f} sec..."
            )

            time.sleep(delay)

class IncompleteModelResponseError(
    RuntimeError
):
    def __init__(
        self,
        message: str,
        *,
        raw_text: str,
        finish_reason: str,
        usage: Any = None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.finish_reason = finish_reason
        self.usage = usage

# =========================================================
# CLI
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run corpus-level ontology induction over sampled patent JSON files."
    )

    parser.add_argument(
        "--experiment-name",
        default="exp12_domain_adaptive_v_generic",
        help="Experiment name used in output metadata.",
    )

    parser.add_argument(
        "--discovery-mode",
        choices=["batch", "document"],
        default="batch",
        help=(
            "Discovery execution strategy. "
            "'batch' preserves the v1.4 multi-document "
            "discovery behavior. 'document' performs "
            "discovery independently for each patent."
        ),
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Number of patents to sample.",
    )

    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed for deterministic patent sampling.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of patents per discovery ontology batch.",
    )

    parser.add_argument(
        "--subontology-size",
        type=int,
        default=10,
        help=(
            "Number of document-level ontologies to "
            "deterministically consolidate into each "
            "sub-ontology when discovery-mode=document."
        ),
    )

    parser.add_argument(
        "--relationship-subject-batch-size",
        type=int,
        default=15,
        help=(
            "Maximum number of candidate subject entities "
            "included in each relationship-discovery call "
            "when --discovery-mode=document. "
            "All discovered entities remain available as "
            "candidate objects."
        ),
    )

    parser.add_argument(
        "--max-relationships-per-subject",
        type=int,
        default=12,
        help=(
            "Maximum number of ontology relationships "
            "that may be returned for a single target "
            "subject during subject-centric relationship "
            "discovery."
        ),
    )

    parser.add_argument(
        "--claims-to-use",
        type=int,
        default=2,
        help="Number of claims to include per patent.",
    )

    parser.add_argument(
        "--chunks-to-use",
        type=int,
        default=2,
        help="Number of description chunks to include per patent.",
    )

    parser.add_argument(
        "--max-output-tokens-discovery",
        type=int,
        default=5000,
        help="Max output tokens for each discovery ontology generation call.",
    )

    parser.add_argument(
        "--max-output-tokens-curation",
        type=int,
        default=7000,
        help="Max output tokens for the curation ontology generation call.",
    )

    parser.add_argument(
        "--curation-relation-partition-size",
        type=int,
        default=250,
        help=(
            "Maximum number of consolidated triples in each v1.10 "
            "relationship-curation partition. Partitions are deterministic "
            "and relation-type specific."
        ),
    )

    parser.add_argument(
        "--curation-entity-partition-size",
        type=int,
        default=100,
        help=(
            "Maximum number of consolidated entities in each deterministic "
            "corpus-level entity-curation partition. Successful calls are checkpointed."
        ),
    )

    parser.add_argument(
        "--prompt-condition",
        choices=[
            "domain_adaptive",
            "generic",
        ],
        default="domain_adaptive",
        help=(
            "Prompting condition used for ontology induction. "
            "'domain_adaptive' uses semiconductor-specific "
            "ontology guidance. 'generic' uses domain-neutral "
            "ontology guidance while preserving the same "
            "pipeline, schemas, controlled relationships, "
            "corpus, and model settings."
        ),
    )

    parser.add_argument(
        "--provider",
        choices=[
            "openai",
            "anthropic",
            "google",
            "local_vllm"
        ],
        default="openai",
        help=(
            "Model API provider. "
            "Supported values: openai, anthropic, google, local_vllm"
        ),
    )

    parser.add_argument(
        "--local-vllm-base-url",
        default=os.getenv(
            "LOCAL_VLLM_BASE_URL",
            "http://localhost:8000/v1",
        ),
        help=(
            "Base URL for the local vLLM "
            "OpenAI-compatible API."
        ),
    )

    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="Provider-specific model identifier.",
    )

    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        default="medium",
        help=(
            "Reasoning effort for supported OpenAI reasoning models. "
            "Experiment 12 uses medium."
        ),
    )

    parser.add_argument(
        "--notes",
        default="",
        help="Optional free-form notes describing this experiment run.",
    )

    parser.add_argument(
        "--patent-data-root",
        default=os.getenv("PATENT_DATA_ROOT"),
        help="Root directory containing patent folders with source.json files.",
    )

    parser.add_argument(
        "--experiments-root",
        default=os.getenv("EXPERIMENTS_ROOT", "/home/kevin/gx10_share/praxis/data/experiments"),
        help="Root directory for experiment outputs.",
    )

    parser.add_argument(
        "--gold-dir",
        default=os.getenv("GOLD_DIR", "/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0"),
        help="Frozen gold standard directory to snapshot.",
    )

    parser.add_argument(
        "--patent-selection-file",
        type=Path,
        default=None,
        help=(
            "Optional existing corpus_selection.json to reuse. "
            "When provided, patent sampling is skipped and the exact stored "
            "patent IDs and batch assignments are used."
        ),
    )

    parser.add_argument(
        "--resume-run-dir",
        type=Path,
        default=None,
        help=(
            "Optional existing corpus run directory to resume. "
            "When provided, the pipeline reuses that exact "
            "output directory and its existing checkpoints "
            "instead of creating a new timestamped run directory."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup and exit before making any LLM calls.",
    )

    parser.add_argument('--execution-backend', choices=['synchronous', 'provider_batch'], default='synchronous')
    parser.add_argument('--batch-workers', type=int, default=16)
    parser.add_argument('--provider-batch-size', type=int, default=100)
    parser.add_argument('--provider-batch-max-bytes', type=int, default=20_000_000)
    parser.add_argument('--batch-poll-seconds', type=float, default=30)
    parser.add_argument('--batch-wait-seconds', type=float, default=90000)
    parser.add_argument('--email-to', default=None, help='Recipient using existing msmtp default account; omitted disables email.')
    parser.add_argument('--email-progress-hours', type=float, default=2)
    args = parser.parse_args()
    try:
        validate_options(args.email_to, args.email_progress_hours)
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.batch_workers, args.provider_batch_size, args.provider_batch_max_bytes, args.batch_poll_seconds, args.batch_wait_seconds) <= 0:
        parser.error('Batch controls must be positive.')
    if args.execution_backend == 'provider_batch' and args.provider == 'local_vllm':
        parser.error('local_vllm has no supported provider Batch API; use synchronous.')

    global OPENAI_REASONING_EFFORT
    OPENAI_REASONING_EFFORT = args.reasoning_effort

    if args.subontology_size < 1:
        parser.error(
            "--subontology-size must be at least 1."
        )

    if args.curation_entity_partition_size < 1 or args.curation_relation_partition_size < 1:
        parser.error("Curation partition sizes must be at least 1.")

    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    if args.relationship_subject_batch_size < 1:
        parser.error(
            "--relationship-subject-batch-size "
            "must be at least 1."
        )

    if args.max_relationships_per_subject < 1:
        parser.error(
            "--max-relationships-per-subject "
            "must be at least 1."
        )

    return args

# =========================================================
# Patent sampling and corpus packet builder
# =========================================================

def get_all_patent_ids(patent_data_root: Path) -> list[str]:
    if not patent_data_root.exists():
        raise FileNotFoundError(f"Patent data root not found: {patent_data_root}")

    return sorted([
        p.name
        for p in patent_data_root.iterdir()
        if p.is_dir() and (p / "source.json").exists()
    ])


def sample_patents(
    patent_data_root: Path,
    sample_size: int,
    sample_seed: int,
) -> list[str]:
    all_patents = get_all_patent_ids(patent_data_root)

    if len(all_patents) < sample_size:
        print(
            f"Warning: requested {sample_size} patents, "
            f"but only found {len(all_patents)}. Using all available patents."
        )
        return all_patents

    rng = random.Random(sample_seed)
    return rng.sample(all_patents, sample_size)


def chunk_list(items: list[str], batch_size: int) -> list[list[str]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    return [
        items[i:i + batch_size]
        for i in range(0, len(items), batch_size)
    ]


def load_patent_source(
    patent_data_root: Path,
    patent_id: str,
) -> dict[str, Any]:
    source_path = patent_data_root / patent_id / "source.json"
    return load_json(source_path)


def extract_cpc_codes(patent: dict[str, Any]) -> list[str]:
    """
    Tries several possible CPC metadata locations.

    This is intentionally defensive because enriched patent JSON structures
    may evolve over time.
    """
    metadata = patent.get("patent_metadata", {}) or {}

    candidates = [
        metadata.get("cpc_codes"),
        metadata.get("cpc"),
        metadata.get("classification_cpc"),
        patent.get("cpc_codes"),
    ]

    for candidate in candidates:
        if isinstance(candidate, list):
            return [str(x).strip() for x in candidate if str(x).strip()]

        if isinstance(candidate, str) and candidate.strip():
            return [candidate.strip()]

    return []


def build_patent_packet(
    patent_data_root: Path,
    patent_id: str,
    *,
    claims_to_use: int,
    chunks_to_use: int,
) -> dict[str, Any]:
    """
    Builds a compact patent packet for corpus-level ontology induction.

    Keeps the input comparable to document-level experiments:
      - title
      - abstract
      - first N claims
      - first N description chunks
      - CPC metadata if available
    """
    patent = load_patent_source(patent_data_root, patent_id)

    patent_metadata = patent.get("patent_metadata", {}) or {}
    document_metadata = patent.get("document_metadata", {}) or {}
    content = patent.get("content", {}) or {}

    title = patent_metadata.get("title") or ""
    abstract = patent_metadata.get("abstract") or ""

    raw_claims = content.get("claims", []) or []
    selected_claims = []

    for idx, claim in enumerate(raw_claims[:claims_to_use], start=1):
        if not isinstance(claim, dict):
            continue

        claim_text = claim.get("claim_text") or claim.get("text") or ""
        if not claim_text:
            continue

        selected_claims.append({
            "claim_number": claim.get("claim_number") or idx,
            "claim_text": claim_text,
        })

    sections = content.get("description", {}).get("sections", []) or []
    selected_chunks = []

    if sections:
        # Preserve the same behavior as ontology_extraction_v2:
        # take chunks from the first description section.
        chunks = sections[0].get("chunks", []) or []

        for idx, chunk in enumerate(chunks[:chunks_to_use], start=1):
            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text") or ""
            if not text:
                continue

            selected_chunks.append({
                "chunk_id": chunk.get("chunk_id") or f"description_chunk_{idx:03d}",
                "section_title": sections[0].get("section_title", ""),
                "text": text,
            })

    packet = {
        "patent_id": patent_id,
        "title": title,
        "abstract": abstract,
        "claims": selected_claims,
        "description_chunks": selected_chunks,
        "cpc_codes": extract_cpc_codes(patent),
        "input_hash": document_metadata.get("input_hash", ""),
    }

    return packet


def build_batch_input(
    *,
    batch_id: str,
    patent_ids: list[str],
    patent_data_root: Path,
    claims_to_use: int,
    chunks_to_use: int,
) -> dict[str, Any]:
    packets = [
        build_patent_packet(
            patent_data_root,
            patent_id,
            claims_to_use=claims_to_use,
            chunks_to_use=chunks_to_use,
        )
        for patent_id in patent_ids
    ]

    return {
        "batch_id": batch_id,
        "patent_count": len(packets),
        "patent_ids": patent_ids,
        "patents": packets,
    }


def write_corpus_selection(
    path: Path,
    *,
    experiment_name: str,
    notes: str,
    ontology_version: str,
    prompt_condition: str,
    entity_prompt_version: str,
    relationship_prompt_version: str,
    curation_prompt_version: str,
    extraction_version: str,
    model: str,
    reasoning_effort: Optional[str],
    sample_seed: int,
    sample_size: int,
    batch_size: int,
    claims_to_use: int,
    chunks_to_use: int,
    selected_patents: list[str],
    patent_batches: list[list[str]],
) -> dict[str, Any]:
    payload = {
        "experiment_name": experiment_name,
        "notes": notes,
        "ontology_version": ontology_version,
        "prompt_condition": prompt_condition,
        "entity_prompt_version": entity_prompt_version,
        "relationship_prompt_version": relationship_prompt_version,
        "curation_prompt_version": curation_prompt_version,
        "extraction_version": extraction_version,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "sample_seed": sample_seed,
        "sample_size": sample_size,
        "batch_size": batch_size,
        "claims_to_use": claims_to_use,
        "chunks_to_use": chunks_to_use,
        "selected_patents": selected_patents,
        "patent_batches": [
            {
                "batch_id": f"batch_{idx:03d}",
                "patent_ids": batch,
            }
            for idx, batch in enumerate(patent_batches, start=1)
        ],
        "created_at_utc": utcnow().isoformat(),
    }

    write_json(path, payload)
    return payload

# =========================================================
# Prompt loading and structured output schemas
# =========================================================

def resolve_prompt_path(prompt_version: str) -> Path:
    """
    Resolve a prompt version to a prompt file.

    """
    prompt_file_map = {
        "v3_corpus_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v3_corpus_discovery_system.txt"
        ),
        "v3_corpus_curation": (
            ONTOLOGY_PROMPTS_ROOT
            / "curation"
            / "v3_corpus_curation_system.txt"
        ),
        "v3-G_corpus_curation": (
            ONTOLOGY_PROMPTS_ROOT
            / "curation"
            / "v3-G_corpus_curation_system.txt"
        ),
        "v4_corpus_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4_corpus_discovery_system.txt"
        ),
        "v4.1_corpus_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.1_corpus_discovery_system.txt"
        ),
        "v4.2_entity_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.2_entity_discovery_system.txt"
        ),
        "v4.2-G_entity_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.2-G_entity_discovery_system.txt"
        ),
        "v4.2_relation_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.2_relation_discovery_system.txt"
        ),
        "v4.3_relation_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.3_relation_discovery_system.txt"
        ),
        "v4.4_relation_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.4_relation_discovery_system.txt"
        ),
        "v4.4-G_relation_discovery": (
            ONTOLOGY_PROMPTS_ROOT
            / "discovery"
            / "v4.4-G_relation_discovery_system.txt"
        ),
    }

    if prompt_version not in prompt_file_map:
        raise ValueError(
            f"Unknown prompt version: {prompt_version}. "
            f"Valid prompt versions: {sorted(prompt_file_map.keys())}"
        )

    return prompt_file_map[prompt_version]


def load_prompt(prompt_version: str) -> tuple[Path, str]:
    path = resolve_prompt_path(prompt_version)
    text = load_text(path)

    return path, text


def build_entity_discovery_user_prompt(
        batch_input: dict[str, Any],
        prompt_condition: str,
    ) -> str:
        """
        Build the user prompt for the entity-discovery stage.

        The system prompt defines the ontology methodology. This user prompt
        supplies the patent batch and reinforces that this call returns entities
        only.
        """
        patent_count = batch_input.get("patent_count", 0)

        if prompt_condition == "domain_adaptive":
            mission_instruction = (
                "Identify a representative inventory of semiconductor ontology "
                "entities from the supplied patent batch."
            )
        elif prompt_condition == "generic":
            mission_instruction = (
                "Identify a representative inventory of ontology entities "
                "from the supplied patent batch."
            )
        else:
            raise ValueError(
                f"Unsupported prompt condition: {prompt_condition!r}"
            )

        return f"""
    {mission_instruction}

    The batch contains {patent_count} patents.

    This is the entity-discovery stage of a two-stage ontology induction protocol.

    Return entities only.

    Do not identify relationships.
    Do not generate triples.
    Do not include a triples field.

    Use only information supported by the supplied patent text.

    Return only valid JSON matching the required entity-discovery schema.

    PATENT BATCH JSON
    =================

    {json.dumps(batch_input, ensure_ascii=False, indent=2)}
    """.strip()

def build_relation_entity_inventory(
        entities: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        """
        Build the compact entity inventory passed to relationship discovery.

        Evidence, patent lists, and evidence counts are intentionally omitted
        because the relationship stage only needs canonical entity names and
        definitions.
        """
        inventory: list[dict[str, str]] = []

        for entity in entities:
            name = str(entity.get("name", "")).strip()
            definition = str(entity.get("definition", "")).strip()

            if not name:
                continue

            inventory.append({
                "name": name,
                "definition": definition,
            })

        if not inventory:
            raise ValueError(
                "Cannot build relationship-discovery prompt because the entity inventory is empty."
            )

        return inventory

def build_relation_discovery_user_prompt(
    *,
    batch_input: dict[str, Any],
    entities: list[dict[str, Any]],
    prompt_condition: str,
    target_subject: Optional[str] = None,
) -> str:
        """
        Build the user prompt for the relationship-discovery stage.

        The relationship stage receives the same patent batch plus a compact,
        immutable inventory of entities produced by entity discovery.
        """
        patent_count = batch_input.get("patent_count", 0)

        if prompt_condition == "domain_adaptive":
            mission_instruction = (
                "Identify grounded ontology relationships among the supplied "
                "entity inventory using the supplied semiconductor patent evidence."
            )
        elif prompt_condition == "generic":
            mission_instruction = (
                "Identify grounded ontology relationships among the supplied "
                "entity inventory using the supplied patent evidence."
            )
        else:
            raise ValueError(
                f"Unsupported prompt condition: {prompt_condition!r}"
            )

        entity_inventory = build_relation_entity_inventory(entities)

        if target_subject is not None:
            target_subject = str(
                target_subject
            ).strip()

            if not target_subject:
                raise ValueError(
                    "target_subject cannot be empty."
                )

        declared_entity_names = {
            str(
                entity.get(
                    "name",
                    "",
                )
            ).strip()
            for entity in entities
            if str(
                entity.get(
                    "name",
                    "",
                )
            ).strip()
        }

        if (
            target_subject is not None
            and target_subject
            not in declared_entity_names
        ):
            raise ValueError(
                "target_subject is not present in "
                f"the declared entity inventory: "
                f"{target_subject}"
            )

        if target_subject is None:
            subject_instruction = """
        SUBJECT CONTRACT
        ================

        Any entity from the declared entity inventory may be
        used as the subject of a relationship.

        Every subject must exactly match a declared entity
        name.
        """.strip()

            target_subject_section = ""

        else:
            subject_instruction = f"""
        TARGET SUBJECT CONTRACT
        =======================

        This inference call is ONLY about relationships whose
        subject is exactly:

        "{target_subject}"

        Every returned triple MUST use exactly this value for
        the "subject" field:

        "{target_subject}"

        Do not return a triple whose subject is any other
        entity.

        Objects may be any entity from the full declared
        entity inventory.

        If the supplied patent evidence does not support any
        valid relationship originating from "{target_subject}",
        return:

        {{"triples": []}}

        Do not invent relationships merely to avoid returning
        an empty array.
        """.strip()

            target_subject_section = f"""
        TARGET SUBJECT
        ==============

        {json.dumps(
            target_subject,
            ensure_ascii=False,
        )}
        """.strip()

        return f"""
    {mission_instruction}

    The batch contains {patent_count} patents.

    This is the relationship-discovery stage of a two-stage ontology induction
    protocol.

    Use only entity names from the declared entity inventory.

    {target_subject_section}

    Every triple subject and object must exactly match one of the declared entity
    names.

    Do not create entities.
    Do not rename entities.
    Do not merge entities.
    Do not use synonyms in place of declared names.
    Do not include an entities field.

    If a relationship requires an entity that is not declared in the inventory,
    omit that relationship.

    Return only valid JSON matching the required relationship-discovery schema.

    TARGET SUBJECT
    ==============

    {json.dumps(
        target_subject,
        ensure_ascii=False,
    )}

    DECLARED ENTITY INVENTORY
    =========================

    {json.dumps(entity_inventory, ensure_ascii=False, indent=2)}

    PATENT BATCH JSON
    =================

    {json.dumps(batch_input, ensure_ascii=False, indent=2)}
    """.strip()

def build_curation_user_prompt(
    *,
    refinement_input: dict[str, Any],
) -> str:

    ontology_json = json.dumps(
        refinement_input,
        indent=2,
        ensure_ascii=False,
    )

    return f"""
You are performing semantic refinement of a consolidated ontology.

The ontology has already undergone deterministic consolidation.

Duplicate entities have already been merged where names matched
deterministically.

Duplicate relationships have already been merged.

Patent provenance and evidence have already been preserved
outside this refinement process.

Your task is NOT to regenerate the ontology.

Instead, refine the existing ontology.

You MAY:

• merge synonymous entities

• improve canonical names

• improve definitions

• remove entities only when they are redundant, unsupported, or semantically subsumed by another entity

• remove redundant relationships

You MUST NOT:

• invent entities

• invent relationships

• invent definitions

• create new concepts unsupported by the ontology

SOURCE LINEAGE REQUIREMENTS

Every returned entity MUST contain at least one
source_entity_id copied exactly from the input ontology.

If an entity is unchanged, source_entity_ids must contain
the ID of that input entity.

If multiple input entities are merged, source_entity_ids
must contain every input entity ID that contributed to the
merged entity.

Every returned relationship MUST contain at least one
source_triple_id copied exactly from the input ontology.

A returned relationship may rename its subject or object
to use refined entity names, but it must remain traceable
to one or more input relationships.

Do not infer, synthesize, or create a relationship by
combining facts from separate entities or relationships.

If no input source_triple_id directly supports a proposed
relationship, OMIT that relationship.

Empty source_entity_ids arrays are invalid.

Empty source_triple_ids arrays are invalid.

Never invent or alter source IDs. Copy them exactly from
the input ontology.

Before returning the result, verify that every entity has
at least one source_entity_id and every relationship has
at least one source_triple_id.

Return ONLY the semantic refinement.

Ontology to refine:

{ontology_json}
"""

CONTROLLED_RELATIONS = [
    "is_a",
    "part_of",
    "occurs_during",
    "uses",
    "produces",
    "removes",
    "caused_by",
    "contributes_to",
    "affects",
    "results_in",
    "mitigated_by",
    "measured_by",
    "has_measurement",
    "has_parameter",
    "has_unit",
    "controls",
    "reports",
    "monitors",
    "triggers",
    "located_in",
]

def build_semantic_refinement_response_schema(
    schema_name: str,
) -> dict[str, Any]:
    """
    Structured output schema for semantic ontology refinement.

    The LLM returns semantic decisions and source-record lineage only.
    Patent provenance and evidence are restored deterministically afterward.
    """
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                            },
                            "class_id": {
                                "type": "string",
                            },
                            "definition": {
                                "type": "string",
                            },
                            "source_entity_ids": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "string",
                                },
                            },
                        },
                        "required": [
                            "name",
                            "class_id",
                            "definition",
                            "source_entity_ids",
                        ],
                        "additionalProperties": False,
                    },
                },
                "triples": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {
                                "type": "string",
                            },
                            "relation": {
                                "type": "string",
                                "enum": CONTROLLED_RELATIONS,
                            },
                            "object": {
                                "type": "string",
                            },
                            "source_triple_ids": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "string",
                                },
                            },
                        },
                        "required": [
                            "subject",
                            "relation",
                            "object",
                            "source_triple_ids",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": [
                "entities",
                "triples",
            ],
            "additionalProperties": False,
        },
    }

def build_entity_discovery_response_schema(
    schema_name: str,
) -> dict[str, Any]:
    """
    Structured output schema for the entity-discovery stage.

    Returns entities only. Relationships are generated in a separate call.
    """
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                            },
                            "class_id": {
                                "type": "string",
                            },
                            "definition": {
                                "type": "string",
                            },
                            "supporting_patents": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                },
                            },
                            "evidence_count": {
                                "type": "integer",
                            },
                            "evidence": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "patent_id": {
                                            "type": "string",
                                        },
                                        "text": {
                                            "type": "string",
                                        },
                                    },
                                    "required": [
                                        "patent_id",
                                        "text",
                                    ],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": [
                            "name",
                            "class_id",
                            "definition",
                            "supporting_patents",
                            "evidence_count",
                            "evidence",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": [
                "entities",
            ],
            "additionalProperties": False,
        },
    }

def build_relation_discovery_response_schema(
    schema_name: str,
    target_subject: Optional[str] = None,
    max_relationships: Optional[int] = None,
) -> dict[str, Any]:
    """
    Structured output schema for the relationship-discovery stage.

    Returns triples only. Triple endpoints must come from the entity inventory
    supplied to the relationship-discovery prompt.
    """
    subject_schema: dict[str, Any] = {
        "type": "string",
    }

    triples_schema: dict[str, Any] = {
        "type": "array",
    }

    triples_schema["items"] = {
        "type": "object",
        "properties": {
            # use the exact existing triple
            # property definitions here
        },
        "required": [
            # keep your existing required fields
        ],
        "additionalProperties": False,
    }

    if max_relationships is not None:
        if max_relationships < 1:
            raise ValueError(
                "max_relationships must be at least 1."
            )

        triples_schema["maxItems"] = (
            max_relationships
        )

    if target_subject is not None:
        subject_schema["const"] = (
            target_subject
        )

    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "triples": {
                    **triples_schema,
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": subject_schema,
                            "relation": {
                                "type": "string",
                                "enum": CONTROLLED_RELATIONS,
                            },
                            "object": {
                                "type": "string",
                            },
                            "supporting_patents": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                },
                            },
                            "evidence_count": {
                                "type": "integer",
                            },
                            "evidence": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "patent_id": {
                                            "type": "string",
                                        },
                                        "text": {
                                            "type": "string",
                                        },
                                    },
                                    "required": [
                                        "patent_id",
                                        "text",
                                    ],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": [
                            "subject",
                            "relation",
                            "object",
                            "supporting_patents",
                            "evidence_count",
                            "evidence",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": [
                "triples",
            ],
            "additionalProperties": False,
        },
    }

def normalize_ontology_payload(payload: Optional[dict[str, Any]]) -> dict[str, Any]:
    """
    Ensures the ontology payload always has entities/triples arrays.
    """
    if not payload:
        return {
            "entities": [],
            "triples": [],
        }

    entities = payload.get("entities", [])
    triples = payload.get("triples", [])

    if not isinstance(entities, list):
        entities = []

    if not isinstance(triples, list):
        triples = []

    return {
        "entities": entities,
        "triples": triples,
    }

def normalize_entity_key(value: Any) -> str:
    """
    Produce the deterministic matching key used to consolidate entity names.

    This key is used only for matching. The final ontology retains a selected
    human-readable entity name.
    """
    return normalize_name(str(value or ""))


def normalize_relation_key(value: Any) -> str:
    """
    Produce a deterministic matching key for controlled relationship labels.
    """
    return normalize_name(str(value or ""))


def merge_string_values(values: list[Any]) -> list[str]:
    """
    Return unique, non-empty string values in stable sorted order.
    """
    merged = {
        str(value).strip()
        for value in values
        if str(value or "").strip()
    }

    return sorted(
        merged,
        key=lambda value: value.casefold(),
    )


def merge_evidence_items(
    evidence_groups: list[list[dict[str, Any]]],
) -> list[dict[str, str]]:
    """
    Merge and deduplicate evidence using patent_id plus evidence text.

    The returned order is stable so identical inputs produce identical output.
    """
    evidence_by_key: dict[
        tuple[str, str],
        dict[str, str],
    ] = {}

    for evidence_group in evidence_groups:
        if not isinstance(evidence_group, list):
            continue

        for item in evidence_group:
            if not isinstance(item, dict):
                continue

            patent_id = str(
                item.get("patent_id", "")
            ).strip()

            text = str(
                item.get("text", "")
            ).strip()

            if not patent_id or not text:
                continue

            key = (
                patent_id.casefold(),
                text.casefold(),
            )

            if key not in evidence_by_key:
                evidence_by_key[key] = {
                    "patent_id": patent_id,
                    "text": text,
                }

    return sorted(
        evidence_by_key.values(),
        key=lambda item: (
            item["patent_id"].casefold(),
            item["text"].casefold(),
        ),
    )


def select_most_common_string(
    values: list[Any],
    *,
    default: str = "",
) -> str:
    """
    Select the most frequent non-empty string deterministically.

    Ties are resolved alphabetically.
    """
    cleaned_values = [
        str(value).strip()
        for value in values
        if str(value or "").strip()
    ]

    if not cleaned_values:
        return default

    counts = Counter(cleaned_values)

    return sorted(
        counts,
        key=lambda value: (
            -counts[value],
            value.casefold(),
            value,
        ),
    )[0]


def select_canonical_entity_name(
    entity_records: list[dict[str, Any]],
) -> str:
    """
    Select a canonical display name for one normalized entity group.

    Selection priority:
      1. Greater total patent support.
      2. More discovery occurrences.
      3. Longer available definition.
      4. Alphabetical order for deterministic tie-breaking.
    """
    variant_records: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for entity in entity_records:
        name = str(entity.get("name", "")).strip()

        if name:
            variant_records[name].append(entity)

    if not variant_records:
        return ""

    ranked_variants: list[
        tuple[int, int, int, str]
    ] = []

    for name, records in variant_records.items():
        supporting_patents = {
            str(patent_id).strip()
            for record in records
            for patent_id in (
                record.get("supporting_patents", []) or []
            )
            if str(patent_id or "").strip()
        }

        longest_definition_length = max(
            (
                len(
                    str(
                        record.get("definition", "")
                    ).strip()
                )
                for record in records
            ),
            default=0,
        )

        ranked_variants.append(
            (
                len(supporting_patents),
                len(records),
                longest_definition_length,
                name,
            )
        )

    ranked_variants.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            -item[2],
            item[3].casefold(),
            item[3],
        )
    )

    return ranked_variants[0][3]


def select_entity_definition(
    entity_records: list[dict[str, Any]],
    *,
    canonical_name: str,
) -> str:
    """
    Select a grounded definition for the consolidated entity.

    Prefer definitions attached to the canonical spelling. Within that set,
    retain the longest definition. Fall back to the longest definition across
    the entire normalized entity group.
    """
    canonical_definitions = [
        str(entity.get("definition", "")).strip()
        for entity in entity_records
        if (
            str(entity.get("name", "")).strip()
            == canonical_name
            and str(entity.get("definition", "")).strip()
        )
    ]

    candidate_definitions = canonical_definitions

    if not candidate_definitions:
        candidate_definitions = [
            str(entity.get("definition", "")).strip()
            for entity in entity_records
            if str(entity.get("definition", "")).strip()
        ]

    if not candidate_definitions:
        return ""

    return sorted(
        candidate_definitions,
        key=lambda value: (
            -len(value),
            value.casefold(),
            value,
        ),
    )[0]


def consolidate_discovery_ontologies(
    discovery_ontologies: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Deterministically consolidate discovery ontologies before LLM refinement.

    The function:
    - groups entities by normalized name;
    - selects one reproducible canonical display name;
    - merges patent support and evidence;
    - recalculates evidence counts;
    - remaps triple endpoints to canonical names;
    - deduplicates triples;
    - merges triple provenance;
    - rejects triples whose endpoints cannot be resolved.

    It intentionally does not attempt semantic synonym resolution. That remains
    the responsibility of the bounded curation/refinement call.
    """
    entity_groups: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    raw_entity_count = 0
    raw_triple_count = 0

    for ontology in discovery_ontologies:
        normalized_ontology = normalize_ontology_payload(
            ontology
        )

        entities = normalized_ontology["entities"]
        triples = normalized_ontology["triples"]

        raw_entity_count += len(entities)
        raw_triple_count += len(triples)

        for entity in entities:
            if not isinstance(entity, dict):
                continue

            entity_key = normalize_entity_key(
                entity.get("name", "")
            )

            if not entity_key:
                continue

            entity_groups[entity_key].append(entity)

    consolidated_entities: list[dict[str, Any]] = []
    canonical_name_by_key: dict[str, str] = {}

    for entity_key in sorted(entity_groups):
        records = entity_groups[entity_key]

        canonical_name = select_canonical_entity_name(
            records
        )

        if not canonical_name:
            continue

        canonical_name_by_key[entity_key] = canonical_name

        class_id = select_most_common_string(
            [
                record.get("class_id", "")
                for record in records
            ]
        )

        definition = select_entity_definition(
            records,
            canonical_name=canonical_name,
        )

        supporting_patents = merge_string_values(
            [
                patent_id
                for record in records
                for patent_id in (
                    record.get(
                        "supporting_patents",
                        [],
                    )
                    or []
                )
            ]
        )

        evidence = merge_evidence_items(
            [
                record.get("evidence", []) or []
                for record in records
            ]
        )

        consolidated_entities.append({
            "name": canonical_name,
            "class_id": class_id,
            "definition": definition,
            "supporting_patents": supporting_patents,
            "evidence_count": len(evidence),
            "evidence": evidence,
        })

    consolidated_entities.sort(
        key=lambda entity: (
            entity["name"].casefold(),
            entity["name"],
        )
    )

    for index, entity in enumerate(
        consolidated_entities,
        start=1,
    ):
        entity["source_entity_id"] = (
            f"ENT_{index:04d}"
        )

    triple_groups: dict[
        tuple[str, str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    rejected_triples: list[dict[str, Any]] = []

    for ontology in discovery_ontologies:
        normalized_ontology = normalize_ontology_payload(
            ontology
        )

        for triple in normalized_ontology["triples"]:
            if not isinstance(triple, dict):
                continue

            subject_key = normalize_entity_key(
                triple.get("subject", "")
            )
            relation_key = normalize_relation_key(
                triple.get("relation", "")
            )
            object_key = normalize_entity_key(
                triple.get("object", "")
            )

            canonical_subject = canonical_name_by_key.get(
                subject_key
            )
            canonical_object = canonical_name_by_key.get(
                object_key
            )

            if (
                not canonical_subject
                or not relation_key
                or not canonical_object
            ):
                rejected_triples.append({
                    "triple": triple,
                    "reason": (
                        "Subject, relation, or object could not "
                        "be resolved during consolidation."
                    ),
                })
                continue

            consolidated_key = (
                normalize_entity_key(canonical_subject),
                relation_key,
                normalize_entity_key(canonical_object),
            )

            triple_groups[consolidated_key].append({
                **triple,
                "subject": canonical_subject,
                "object": canonical_object,
            })

    consolidated_triples: list[dict[str, Any]] = []

    for triple_key in sorted(triple_groups):
        records = triple_groups[triple_key]

        subject = str(
            records[0].get("subject", "")
        ).strip()

        object_name = str(
            records[0].get("object", "")
        ).strip()

        relation = select_most_common_string(
            [
                record.get("relation", "")
                for record in records
            ]
        )

        supporting_patents = merge_string_values(
            [
                patent_id
                for record in records
                for patent_id in (
                    record.get(
                        "supporting_patents",
                        [],
                    )
                    or []
                )
            ]
        )

        evidence = merge_evidence_items(
            [
                record.get("evidence", []) or []
                for record in records
            ]
        )

        consolidated_triples.append({
            "subject": subject,
            "relation": relation,
            "object": object_name,
            "supporting_patents": supporting_patents,
            "evidence_count": len(evidence),
            "evidence": evidence,
        })

    consolidated_triples.sort(
        key=lambda triple: (
            triple["subject"].casefold(),
            triple["relation"].casefold(),
            triple["object"].casefold(),
        )
    )

    for index, triple in enumerate(
        consolidated_triples,
        start=1,
    ):
        triple["source_triple_id"] = (
            f"TRI_{index:04d}"
        )

    consolidated_ontology = {
        "entities": consolidated_entities,
        "triples": consolidated_triples,
    }

    consolidation_metadata = {
        "input_ontology_count": len(
            discovery_ontologies
        ),
        "raw_entity_count": raw_entity_count,
        "consolidated_entity_count": len(
            consolidated_entities
        ),
        "removed_duplicate_entity_count": (
            raw_entity_count
            - len(consolidated_entities)
        ),
        "raw_triple_count": raw_triple_count,
        "consolidated_triple_count": len(
            consolidated_triples
        ),
        "removed_duplicate_or_invalid_triple_count": (
            raw_triple_count
            - len(consolidated_triples)
        ),
        "rejected_triple_count": len(
            rejected_triples
        ),
        "rejected_triples": rejected_triples,
    }

    return (
        consolidated_ontology,
        consolidation_metadata,
    )

def build_refinement_input(
    consolidated_ontology: dict[str, Any],
) -> dict[str, Any]:
    """
    Build the compact ontology representation supplied to semantic refinement.

    Full patent identifiers and evidence text remain in the deterministic
    consolidated ontology. This compact representation provides stable source
    IDs so the LLM can report exactly which consolidated records contributed
    to each refined entity and triple.
    """
    refinement_entities: list[dict[str, Any]] = []

    for entity in consolidated_ontology.get(
        "entities",
        [],
    ):
        source_entity_id = str(
            entity["source_entity_id"]
        ).strip()

        supporting_patents = (
            entity.get("supporting_patents", []) or []
        )

        evidence = entity.get("evidence", []) or []

        refinement_entities.append({
            "source_entity_id": source_entity_id,
            "name": str(entity.get("name", "")).strip(),
            "class_id": str(
                entity.get("class_id", "")
            ).strip(),
            "definition": str(
                entity.get("definition", "")
            ).strip(),
            "supporting_patent_count": len(
                supporting_patents
            ),
            "evidence_count": len(evidence),
        })

    refinement_triples: list[dict[str, Any]] = []

    for triple in consolidated_ontology.get(
        "triples",
        [],
    ):
        source_triple_id = str(
            triple["source_triple_id"]
        ).strip()

        supporting_patents = (
            triple.get("supporting_patents", []) or []
        )

        evidence = triple.get("evidence", []) or []

        refinement_triples.append({
            "source_triple_id": source_triple_id,
            "subject": str(
                triple.get("subject", "")
            ).strip(),
            "relation": str(
                triple.get("relation", "")
            ).strip(),
            "object": str(
                triple.get("object", "")
            ).strip(),
            "supporting_patent_count": len(
                supporting_patents
            ),
            "evidence_count": len(evidence),
        })

    return {
        "entity_count": len(refinement_entities),
        "triple_count": len(refinement_triples),
        "entities": refinement_entities,
        "triples": refinement_triples,
    }

def rehydrate_semantic_refinement(
    *,
    consolidated_ontology: dict[str, Any],
    semantic_refinement: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Rebuild the final ontology by applying semantic refinement decisions
    to the full deterministic consolidated ontology.

    The semantic refinement contains compact source IDs only.
    This function restores supporting patents and evidence from the
    deterministic consolidated ontology.

    Returns:
        final_ontology
        rehydration_metadata
    """

    consolidated_entities = (
        consolidated_ontology.get("entities", [])
    )
    consolidated_triples = (
        consolidated_ontology.get("triples", [])
    )

    semantic_entities = semantic_refinement.get("entities", [])
    semantic_triples = semantic_refinement.get("triples", [])

    # ---------------------------------------------------------
    # Validate required semantic lineage
    # ---------------------------------------------------------

    entities_without_source_ids: list[str] = []

    for semantic_entity in semantic_entities:
        source_entity_ids = [
            str(source_id).strip()
            for source_id in semantic_entity.get(
                "source_entity_ids",
                [],
            )
            if str(source_id).strip()
        ]

        if not source_entity_ids:
            entity_name = str(
                semantic_entity.get("name", "")
            ).strip()

            entities_without_source_ids.append(
                entity_name or "<unnamed entity>"
            )


    triples_without_source_ids: list[str] = []

    for semantic_triple in semantic_triples:
        source_triple_ids = [
            str(source_id).strip()
            for source_id in semantic_triple.get(
                "source_triple_ids",
                [],
            )
            if str(source_id).strip()
        ]

        if not source_triple_ids:
            subject = str(
                semantic_triple.get("subject", "")
            ).strip()

            relation = str(
                semantic_triple.get("relation", "")
            ).strip()

            object_name = str(
                semantic_triple.get("object", "")
            ).strip()

            triples_without_source_ids.append(
                f"{subject} --{relation}--> {object_name}"
            )


    if (
        entities_without_source_ids
        or triples_without_source_ids
    ):
        error_lines = [
            "Semantic refinement returned records without required source lineage."
        ]

        if entities_without_source_ids:
            error_lines.append("")
            error_lines.append(
                "Entities without source_entity_ids "
                f"({len(entities_without_source_ids)}):"
            )

            error_lines.extend(
                f"  - {entity_name}"
                for entity_name
                in entities_without_source_ids
            )

        if triples_without_source_ids:
            error_lines.append("")
            error_lines.append(
                "Triples without source_triple_ids "
                f"({len(triples_without_source_ids)}):"
            )

            error_lines.extend(
                f"  - {triple_description}"
                for triple_description
                in triples_without_source_ids
            )

        raise ValueError(
            "\n".join(error_lines)
        )

    # ---------------------------------------------------------
    # Build deterministic source-ID lookups
    # ---------------------------------------------------------

    entity_by_source_id: dict[str, dict[str, Any]] = {}

    for full_entity in consolidated_entities:

        source_entity_id = str(
            full_entity["source_entity_id"]
        )

        if source_entity_id in entity_by_source_id:
            raise ValueError(
                f"Duplicate source_entity_id: "
                f"{source_entity_id}"
            )

        entity_by_source_id[source_entity_id] = full_entity

    triple_by_source_id: dict[str, dict[str, Any]] = {}

    for full_triple in consolidated_triples:

        source_triple_id = str(
            full_triple["source_triple_id"]
        )

        if source_triple_id in triple_by_source_id:
            raise ValueError(
                f"Duplicate source_triple_id: "
                f"{source_triple_id}"
            )

        triple_by_source_id[source_triple_id] = full_triple

    # ---------------------------------------------------------
    # Rehydrate entities
    # ---------------------------------------------------------

    final_entities: list[dict[str, Any]] = []

    used_entity_source_ids: set[str] = set()
    duplicate_entity_source_ids: set[str] = set()
    unknown_entity_source_ids: set[str] = set()

    for semantic_entity in semantic_entities:
        source_entity_ids = [
            str(source_id).strip()
            for source_id in semantic_entity.get(
                "source_entity_ids",
                [],
            )
            if str(source_id).strip()
        ]

        source_entities: list[dict[str, Any]] = []
        has_unknown_entity_source = False

        for source_entity_id in source_entity_ids:
            if source_entity_id not in entity_by_source_id:
                unknown_entity_source_ids.add(source_entity_id)
                has_unknown_entity_source = True
                continue

            if source_entity_id in used_entity_source_ids:
                duplicate_entity_source_ids.add(
                    source_entity_id
                )

            used_entity_source_ids.add(source_entity_id)
            source_entities.append(
                entity_by_source_id[source_entity_id]
            )

        if has_unknown_entity_source:
            continue

        supporting_patents: list[str] = []
        evidence: list[dict[str, Any]] = []

        for source_entity in source_entities:
            supporting_patents.extend(
                source_entity.get("supporting_patents", [])
            )
            evidence.extend(
                source_entity.get("evidence", [])
            )

        supporting_patents = sorted(
            {
                str(patent_id).strip()
                for patent_id in supporting_patents
                if str(patent_id).strip()
            }
        )

        evidence = deduplicate_evidence_items(evidence)

        final_entities.append(
            {
                "name": str(
                    semantic_entity.get("name", "")
                ).strip(),
                "class_id": str(
                    semantic_entity.get("class_id", "")
                ).strip(),
                "definition": str(
                    semantic_entity.get("definition", "")
                ).strip(),
                "supporting_patents": supporting_patents,
                "evidence_count": len(evidence),
                "evidence": evidence,
            }
        )

    if unknown_entity_source_ids:
        raise ValueError(
            "Semantic refinement referenced unknown entity IDs: "
            + ", ".join(sorted(unknown_entity_source_ids))
        )

    if duplicate_entity_source_ids:
        raise ValueError(
            "Semantic refinement reused entity source IDs: "
            + ", ".join(sorted(duplicate_entity_source_ids))
        )

    # ---------------------------------------------------------
    # Validate final entity names
    # ---------------------------------------------------------

    final_entity_names = {
        str(entity.get("name", "")).strip()
        for entity in final_entities
        if str(entity.get("name", "")).strip()
    }

    if len(final_entity_names) != len(final_entities):
        raise ValueError(
            "Semantic refinement produced duplicate or empty "
            "final entity names"
        )

    # ---------------------------------------------------------
    # Rehydrate triples
    # ---------------------------------------------------------

    final_triples: list[dict[str, Any]] = []

    seen_triple_source_ids: set[str] = set()
    used_triple_source_ids: set[str] = set()
    duplicate_triple_source_ids: set[str] = set()
    unknown_triple_source_ids: set[str] = set()
    removed_invalid_endpoint_triples: list[
        dict[str, Any]
    ] = []

    for semantic_triple in semantic_triples:
        source_triple_ids = [
            str(source_id).strip()
            for source_id in semantic_triple.get(
                "source_triple_ids",
                [],
            )
            if str(source_id).strip()
        ]

        source_triples: list[dict[str, Any]] = []
        has_unknown_triple_source = False

        for source_triple_id in source_triple_ids:
            if source_triple_id not in triple_by_source_id:
                unknown_triple_source_ids.add(
                    source_triple_id
                )
                has_unknown_triple_source = True
                continue

            if source_triple_id in seen_triple_source_ids:
                duplicate_triple_source_ids.add(
                    source_triple_id
                )

            seen_triple_source_ids.add(
                source_triple_id
            )

            source_triples.append(
                triple_by_source_id[source_triple_id]
            )

        if has_unknown_triple_source:
            continue

        subject = str(
            semantic_triple.get("subject", "")
        ).strip()

        relation = str(
            semantic_triple.get("relation", "")
        ).strip()

        object_name = str(
            semantic_triple.get("object", "")
        ).strip()

        missing_subject = (
            subject not in final_entity_names
        )

        missing_object = (
            object_name not in final_entity_names
        )

        if missing_subject or missing_object:
            removed_invalid_endpoint_triples.append(
                {
                    "subject": subject,
                    "relation": relation,
                    "object": object_name,
                    "source_triple_ids": list(
                        source_triple_ids
                    ),
                    "missing_subject": missing_subject,
                    "missing_object": missing_object,
                    "removal_reason": (
                        "endpoint_not_retained_in_"
                        "semantic_entity_set"
                    ),
                }
            )
            continue

        used_triple_source_ids.update(
            source_triple_ids
        )

        supporting_patents: list[str] = []
        evidence: list[dict[str, Any]] = []

        for source_triple in source_triples:
            supporting_patents.extend(
                source_triple.get(
                    "supporting_patents",
                    [],
                )
            )
            evidence.extend(
                source_triple.get(
                    "evidence",
                    [],
                )
            )

        supporting_patents = sorted(
            {
                str(patent_id).strip()
                for patent_id in supporting_patents
                if str(patent_id).strip()
            }
        )

        evidence = deduplicate_evidence_items(
            evidence
        )

        final_triples.append(
            {
                "subject": subject,
                "relation": relation,
                "object": object_name,
                "supporting_patents": supporting_patents,
                "evidence_count": len(evidence),
                "evidence": evidence,
            }
        )

    if unknown_triple_source_ids:
        raise ValueError(
            "Semantic refinement referenced unknown triple IDs: "
            + ", ".join(sorted(unknown_triple_source_ids))
        )

    if duplicate_triple_source_ids:
        raise ValueError(
            "Semantic refinement reused triple source IDs: "
            + ", ".join(sorted(duplicate_triple_source_ids))
        )

    # ---------------------------------------------------------
    # Deterministic ordering
    # ---------------------------------------------------------

    final_entities.sort(
        key=lambda entity: normalize_entity_key(
            entity.get("name", "")
        )
    )

    final_triples.sort(
        key=lambda triple: (
            normalize_entity_key(
                triple.get("subject", "")
            ),
            normalize_relation_key(
                triple.get("relation", "")
            ),
            normalize_entity_key(
                triple.get("object", "")
            ),
        )
    )

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    all_entity_source_ids = set(entity_by_source_id)
    all_triple_source_ids = set(triple_by_source_id)

    removed_entity_source_ids = sorted(
        all_entity_source_ids - used_entity_source_ids
    )

    removed_triple_source_ids = sorted(
        all_triple_source_ids - used_triple_source_ids
    )

    merged_entity_count = sum(
        1
        for entity in semantic_entities
        if len(entity.get("source_entity_ids", [])) > 1
    )

    merged_triple_count = sum(
        1
        for triple in semantic_triples
        if len(triple.get("source_triple_ids", [])) > 1
    )

    final_ontology = {
        "entities": final_entities,
        "triples": final_triples,
    }

    rehydration_metadata = {
        "consolidated_entity_count": len(
            consolidated_entities
        ),
        "semantic_entity_count": len(
            semantic_entities
        ),
        "final_entity_count": len(final_entities),
        "merged_entity_count": merged_entity_count,
        "removed_entity_source_count": len(
            removed_entity_source_ids
        ),
        "removed_entity_source_ids": (
            removed_entity_source_ids
        ),

        "consolidated_triple_count": len(
            consolidated_triples
        ),
        "semantic_triple_count": len(
            semantic_triples
        ),
        "final_triple_count": len(final_triples),
        "merged_triple_count": merged_triple_count,
        "removed_triple_source_count": len(
            removed_triple_source_ids
        ),
        "removed_triple_source_ids": (
            removed_triple_source_ids
        ),

        "removed_invalid_endpoint_triple_count": len(
            removed_invalid_endpoint_triples
        ),

        "removed_invalid_endpoint_triples": (
            removed_invalid_endpoint_triples
        ),

        "removed_invalid_endpoint_source_triple_ids": sorted(
            {
                source_triple_id
                for triple
                in removed_invalid_endpoint_triples
                for source_triple_id
                in triple.get(
                    "source_triple_ids",
                    [],
                )
            }
        ),

        "final_supporting_patent_count": len(
            {
                patent_id
                for entity in final_entities
                for patent_id in entity.get(
                    "supporting_patents",
                    [],
                )
            }
            |
            {
                patent_id
                for triple in final_triples
                for patent_id in triple.get(
                    "supporting_patents",
                    [],
                )
            }
        ),
        "final_entity_evidence_count": sum(
            len(entity.get("evidence", []))
            for entity in final_entities
        ),
        "final_triple_evidence_count": sum(
            len(triple.get("evidence", []))
            for triple in final_triples
        ),
    }

    return final_ontology, rehydration_metadata

# =========================================================
# Merge ontology generation
# =========================================================

def build_model_client(
    provider: str,
    *,
    local_vllm_base_url: Optional[str] = None,
) -> Any:
    """
    Build the native API client for the requested provider.
    """
    if provider == "openai":
        api_key = os.getenv(
            "OPENAI_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set."
            )

        return OpenAI(
            api_key=api_key
        )

    if provider == "anthropic":
        api_key = os.getenv(
            "ANTHROPIC_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set."
            )

        return Anthropic(
            api_key=api_key,
            max_retries=5,
        )

    if provider == "google":
        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set."
            )

        return genai.Client(
            api_key=api_key
        )

    if provider == "local_vllm":
        base_url = (
            local_vllm_base_url
            or os.getenv(
                "LOCAL_VLLM_BASE_URL"
            )
            or "http://localhost:8000/v1"
        )

        return OpenAI(
            base_url=base_url,
            api_key="local",

            # Local 32B inference can take much longer than hosted API requests, setting timeout to 6 hours to avoid premature termination.
            timeout=21600.0,

            # Let our own wrapper control retries.
            max_retries=0,
        )

    raise ValueError(
        f"Unsupported provider: {provider}"
    )

def extract_json_schema(
    response_schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract the underlying JSON Schema from the
    OpenAI structured-output wrapper.

    If an unwrapped schema is supplied, return it unchanged.
    """
    if (
        response_schema.get("type")
        == "json_schema"
        and isinstance(
            response_schema.get("schema"),
            dict,
        )
    ):
        return response_schema["schema"]

    return response_schema

def call_openai_json(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
    reasoning_effort: str = "medium",
    stage_name: str = "Model JSON generation",
) -> tuple[bool, Optional[dict[str, Any]], str, Optional[str]]:
    """
    Calls OpenAI Responses API and attempts to parse JSON output.

    Returns:
      valid_json, parsed_payload, raw_text, parse_error
    """
    request = {
        "model": model,
        "max_output_tokens": max_output_tokens,
        "text": {
            "format": response_schema
        },
        "input": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    }

    SUPPORTED_REASONING_MODELS = {
        "gpt-5.5",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "o3",
    }

    if model in SUPPORTED_REASONING_MODELS:
        request["reasoning"] = {
            "effort": reasoning_effort
        }

    response = client.responses.create(
        **request
    )

    if response.status != "completed":
        reason = None

        if response.incomplete_details is not None:

            reason = response.incomplete_details.reason

            raise RuntimeError(
                f"{stage_name} response incomplete: "
                f"status={response.status}, "
                f"reason={reason}, "
                f"usage={response.usage}"
            )
    
    raw_text = response.output_text
    parse_error = None
    parsed_payload = None
    valid_json = True

    try:
        parsed_payload = json.loads(raw_text)
    except Exception as e:
        valid_json = False
        parse_error = str(e)

    return valid_json, parsed_payload, raw_text, parse_error

def get_gemini_finish_reason(
    response: Any,
) -> str:
    """
    Return the first Gemini candidate's finish reason
    as a normalized string.
    """
    candidates = getattr(
        response,
        "candidates",
        None,
    ) or []

    if not candidates:
        return "missing_candidate"

    finish_reason = getattr(
        candidates[0],
        "finish_reason",
        None,
    )

    if finish_reason is None:
        return "missing_finish_reason"

    value = getattr(
        finish_reason,
        "value",
        None,
    )

    if value is not None:
        return str(value).lower()

    return str(
        finish_reason
    ).lower()

def sanitize_json_schema_for_anthropic(
    schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Return an Anthropic-compatible copy of a JSON Schema.

    Anthropic structured outputs support the structural constraints used by
    this pipeline (including enum, const, required, additionalProperties,
    and minItems values 0/1), but do not support maxItems. The original
    schema remains unchanged for other providers.

    For maxItems, preserve the intended constraint as schema description
    text while removing the unsupported grammar keyword. The relationship
    prompt continues to carry the same behavioral limit.
    """
    import copy

    sanitized = copy.deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if "maxItems" in node:
                max_items = node.pop("maxItems")
                note = f"Return no more than {max_items} items."
                description = node.get("description")
                node["description"] = (
                    f"{description} {note}".strip()
                    if description
                    else note
                )

            # Anthropic supports minItems only for 0 or 1. Fail loudly if a
            # future schema introduces a different value rather than silently
            # weakening an experimental constraint.
            if (
                "minItems" in node
                and node["minItems"] not in (0, 1)
            ):
                raise ValueError(
                    "Anthropic structured outputs support minItems only "
                    f"for values 0 or 1; found {node['minItems']}."
                )

            for value in node.values():
                visit(value)

        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(sanitized)
    return sanitized


def call_anthropic_json(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
    reasoning_effort: Optional[str] = None,
    stage_name: str = "Model JSON generation",
) -> tuple[
    bool,
    Optional[dict[str, Any]],
    str,
    Optional[str],
]:
    """
    Call the native Anthropic Messages API using
    structured JSON output.

    Returns:
      valid_json
      parsed_payload
      raw_text
      parse_error
    """
    json_schema = extract_json_schema(
        response_schema
    )
    json_schema = sanitize_json_schema_for_anthropic(
        json_schema
    )

    request = {
        "model": model,
        "max_tokens": max_output_tokens,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "output_config": {
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": json_schema,
            },
        },
    }

    print(
        f"Model provider: anthropic | "
        f"model: {model} | "
        f"stage: {stage_name}"
    )

    with client.messages.stream(
        **request
    ) as stream:
        response = stream.get_final_message()

    stop_reason = response.stop_reason

    if stop_reason != "end_turn":
        usage = getattr(
            response,
            "usage",
            None,
        )

        raise RuntimeError(
            f"{stage_name} response incomplete: "
            f"stop_reason={stop_reason}, "
            f"usage={usage}"
        )

    text_blocks = [
        block.text
        for block in response.content
        if getattr(
            block,
            "type",
            None,
        ) == "text"
        and getattr(
            block,
            "text",
            None,
        )
    ]

    raw_text = "".join(
        text_blocks
    ).strip()

    parsed_payload: Optional[
        dict[str, Any]
    ] = None

    parse_error: Optional[str] = None
    valid_json = True

    try:
        parsed_payload = json.loads(
            raw_text
        )
    except Exception as exc:
        valid_json = False
        parse_error = str(exc)

    return (
        valid_json,
        parsed_payload,
        raw_text,
        parse_error,
    )

def call_gemini_json(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
    stage_name: str = "Model JSON generation",
) -> tuple[
    bool,
    Optional[dict[str, Any]],
    str,
    Optional[str],
]:
    """
    Call the native Gemini generateContent API using
    structured JSON output.

    Returns:
      valid_json
      parsed_payload
      raw_text
      parse_error
    """
    json_schema = extract_json_schema(
        response_schema
    )

    print(
        f"Model provider: google | "
        f"model: {model} | "
        f"stage: {stage_name}"
    )

    def generate_gemini_response() -> Any:
        return client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,

                thinking_config=types.ThinkingConfig(
                    thinking_level="low",
                ),

                max_output_tokens=max_output_tokens,

                response_mime_type=(
                    "application/json"
                ),

                response_json_schema=(
                    json_schema
                ),
            ),
        )


    response = execute_with_retries(
        provider="google",
        stage_name=stage_name,
        operation=generate_gemini_response,
    )

    finish_reason = get_gemini_finish_reason(
        response
    )

    completed_finish_reasons = {
        "stop",
        "finish_reason_stop",
    }

    if finish_reason not in completed_finish_reasons:
        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        raise RuntimeError(
            f"{stage_name} response incomplete: "
            f"finish_reason={finish_reason}, "
            f"usage={usage}"
        )

    raw_text = (
        response.text or ""
    ).strip()

    parsed_payload: Optional[
        dict[str, Any]
    ] = None

    parse_error: Optional[str] = None
    valid_json = True

    try:
        parsed_payload = json.loads(
            raw_text
        )
    except Exception as exc:
        valid_json = False
        parse_error = str(exc)

    return (
        valid_json,
        parsed_payload,
        raw_text,
        parse_error,
    )

def call_local_vllm_json(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
    stage_name: str = "Model JSON generation",
) -> tuple[
    bool,
    Optional[dict[str, Any]],
    str,
    Optional[str],
]:
    """
    Call a local vLLM OpenAI-compatible Chat
    Completions endpoint using strict JSON Schema.

    Returns:
      valid_json
      parsed_payload
      raw_text
      parse_error
    """
    json_schema = extract_json_schema(
        response_schema
    )

    schema_name = str(
        response_schema.get(
            "name",
            "ontology_response",
        )
    ).strip()

    if not schema_name:
        schema_name = "ontology_response"

    print(
        f"Model provider: local_vllm | "
        f"model: {model} | "
        f"stage: {stage_name}"
    )

    effective_system_prompt = system_prompt

    #if model == "nemotron-nano-12b-v2":
    #    effective_system_prompt = (
    #        "/no_think\n\n"
    #        + system_prompt
    #    )

    extra_body: dict[str, Any] = {}

    if model.startswith("qwen"):
        extra_body = {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
            "repetition_penalty": 1.05,
            "frequency_penalty": 0.2,
        }

    def generate_local_response() -> Any:
        return (
            client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                temperature=0,
                max_tokens=max_output_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                },
                extra_body=extra_body,
            )
        )

    response = execute_with_retries(
        provider="local_vllm",
        stage_name=stage_name,
        operation=generate_local_response,
    )

    if not response.choices:
        raise RuntimeError(
            f"{stage_name} returned no choices."
        )

    choice = response.choices[0]

    finish_reason = str(
        choice.finish_reason or ""
    ).strip().lower()

    raw_text = str(
            choice.message.content or ""
        ).strip()

    if finish_reason != "stop":
        raise IncompleteModelResponseError(
            (
                f"{stage_name} response incomplete: "
                f"finish_reason={finish_reason}, "
                f"usage={response.usage}"
            ),
            raw_text=raw_text,
            finish_reason=finish_reason,
            usage=response.usage,
        )

    parsed_payload: Optional[
        dict[str, Any]
    ] = None

    parse_error: Optional[str] = None
    valid_json = True

    try:
        parsed_payload = json.loads(
            raw_text
        )
    except Exception as exc:
        valid_json = False
        parse_error = str(exc)

    return (
        valid_json,
        parsed_payload,
        raw_text,
        parse_error,
    )

def call_model_json(
    *,
    provider: str,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
    reasoning_effort: Optional[str] = None,
    stage_name: str = "Model JSON generation",
) -> tuple[
    bool,
    Optional[dict[str, Any]],
    str,
    Optional[str],
]:
    """
    Dispatch a structured JSON request to the
    selected provider.
    """
    if _BATCH_EXECUTOR is not None:
        return _BATCH_EXECUTOR.call(
            provider=provider, client=client, model=model,
            system_prompt=system_prompt, user_prompt=user_prompt,
            response_schema=response_schema, max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort or OPENAI_REASONING_EFFORT,
            stage_name=stage_name,
            sanitize_anthropic=sanitize_json_schema_for_anthropic,
        )

    if provider == "openai":
        return call_openai_json(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            reasoning_effort=(
                reasoning_effort
                if reasoning_effort is not None
                else OPENAI_REASONING_EFFORT
            ),
            stage_name=stage_name,
        )

    if provider == "anthropic":
        return call_anthropic_json(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            stage_name=stage_name,
        )

    if provider == "google":
        return call_gemini_json(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            stage_name=stage_name,
        )

    if provider == "local_vllm":
        return call_local_vllm_json(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            stage_name=stage_name,
        )

    raise ValueError(
        f"Unsupported provider: {provider}"
    )

def run_discovery_ontology_batch(
    *,
    provider: str,
    client: Any,
    model: str,
    notes: str,
    batch_id: str,
    batch_input: dict[str, Any],
    output_dir: Path,
    prompt_condition: str,
    entity_system_prompt: str,
    entity_system_prompt_path: Path,
    entity_prompt_version: str,
    relation_system_prompt: str,
    relation_system_prompt_path: Path,
    relation_prompt_version: str,
    entity_max_output_tokens: int,
    relation_max_output_tokens: int,
    max_relationships_per_subject: int = 12,
    relationship_subject_batch_size: Optional[
        int
    ] = None,
    input_dir_name: str = "corpus_input",
    discovery_dir_name: str = "discovery_ontologies",
) -> dict[str, Any]:
    """
    Runs one two-stage discovery ontology induction batch.

    Stage 1 discovers entities from the patent batch.
    Stage 2 discovers relationships among the Stage 1 entity inventory.

    Writes:
      corpus_input/batch_XXX_input.json

      discovery_ontologies/batch_XXX_entity_raw_output.json
      discovery_ontologies/batch_XXX_entity_ontology.json

      discovery_ontologies/batch_XXX_relation_raw_output.json
      discovery_ontologies/batch_XXX_relation_ontology.json

      discovery_ontologies/batch_XXX_discovery_ontology.json
      discovery_ontologies/batch_XXX_metadata.json
    """
    corpus_input_dir = (
        output_dir
        / input_dir_name
    )

    discovery_dir = (
        output_dir
        / discovery_dir_name
    )

    batch_input_path = corpus_input_dir / f"{batch_id}_input.json"

    entity_raw_output_path = (
        discovery_dir / f"{batch_id}_entity_raw_output.json"
    )
    entity_ontology_path = (
        discovery_dir / f"{batch_id}_entity_ontology.json"
    )

    relation_raw_output_path = (
        discovery_dir / f"{batch_id}_relation_raw_output.json"
    )
    relation_ontology_path = (
        discovery_dir / f"{batch_id}_relation_ontology.json"
    )

    discovery_ontology_path = (
        discovery_dir / f"{batch_id}_discovery_ontology.json"
    )
    metadata_path = discovery_dir / f"{batch_id}_metadata.json"

    write_json(batch_input_path, batch_input)

    # =========================================================
    # STAGE 1: ENTITY DISCOVERY
    # =========================================================

    entity_user_prompt = build_entity_discovery_user_prompt(
        batch_input,
        prompt_condition=prompt_condition,
    )

    # =========================================================
    # RESUME: REUSE COMPLETED ENTITY DISCOVERY
    # =========================================================

    entity_checkpoint_reused = False

    if (
        entity_ontology_path.exists()
        and entity_raw_output_path.exists()
    ):
        entity_checkpoint_reused = True

        print(
            f"  Resume: reusing entity discovery "
            f"checkpoint for {batch_id}"
        )

        entity_ontology = load_json(
            entity_ontology_path
        )

        entity_raw_payload = load_json(
            entity_raw_output_path
        )

        entities = entity_ontology.get(
            "entities",
            [],
        )

        if not isinstance(
            entities,
            list,
        ) or not entities:
            raise RuntimeError(
                "Existing entity checkpoint contains "
                f"no valid entities: {entity_ontology_path}"
            )

        entity_valid_json = bool(
            entity_raw_payload.get(
                "valid_json",
                False,
            )
        )

        entity_parse_error = (
            entity_raw_payload.get(
                "parse_error"
            )
        )

        entity_raw_text = (
            entity_raw_payload.get(
                "raw_response",
                "",
            )
        )

        if not entity_valid_json:
            raise RuntimeError(
                "Existing entity checkpoint is not "
                f"marked valid: {entity_raw_output_path}"
            )

        # No new model call occurs during resume.
        entity_started_at = utcnow()
        entity_finished_at = entity_started_at
        entity_elapsed_seconds = 0.0

        print(
            f"  Reused entities: "
            f"{len(entities)}"
        )

    else:
        entity_started_at = utcnow()
        entity_perf_started = time.perf_counter()

        try:
            (
                entity_valid_json,
                entity_parsed_payload,
                entity_raw_text,
                entity_parse_error,
            ) = call_model_json(
                provider=provider,
                client=client,
                model=model,
                system_prompt=entity_system_prompt,
                user_prompt=entity_user_prompt,
                response_schema=(
                    build_entity_discovery_response_schema(
                        f"{batch_id}_entity_discovery"
                    )
                ),
                max_output_tokens=(
                    entity_max_output_tokens
                ),
                stage_name=(
                    f"Entity discovery for {batch_id}"
                ),
            )

        except IncompleteModelResponseError as exc:
            incomplete_path = (
                discovery_dir
                / f"{batch_id}_entity_incomplete_raw_output.txt"
            )

            incomplete_path.write_text(
                exc.raw_text,
                encoding="utf-8",
            )

            print(
                f"Saved incomplete entity output: "
                f"{incomplete_path}"
            )

            raise

        entity_perf_finished = (
            time.perf_counter()
        )

        entity_finished_at = utcnow()

        entity_elapsed_seconds = (
            entity_perf_finished
            - entity_perf_started
        )

        print(
            f"  Entity discovery elapsed: "
            f"{entity_elapsed_seconds:.2f} seconds"
        )

        if not entity_valid_json:
            write_json(
                entity_raw_output_path,
                {
                    "raw_response": (
                        entity_raw_text
                    ),
                    "valid_json": (
                        entity_valid_json
                    ),
                    "parse_error": (
                        entity_parse_error
                    ),
                },
            )

            raise RuntimeError(
                f"Entity discovery failed for {batch_id}: "
                f"{entity_parse_error or 'invalid JSON'}"
            )

        entities = (
            entity_parsed_payload.get(
                "entities",
                [],
            )
        )

        if not entities:
            raise RuntimeError(
                "Entity discovery returned no "
                f"entities for {batch_id}."
            )

        entity_ontology = {
            "entities": entities,
        }

        write_json(
            entity_raw_output_path,
            {
                "raw_response": (
                    entity_raw_text
                ),
                "valid_json": (
                    entity_valid_json
                ),
                "parse_error": (
                    entity_parse_error
                ),
            },
        )

        write_json(
            entity_ontology_path,
            entity_ontology,
        )

    # =========================================================
    # STAGE 2: RELATIONSHIP DISCOVERY
    # =========================================================

    relation_started_at = utcnow()

    (
        triples,
        relationship_discovery_metadata,
    ) = run_relationship_discovery(
        provider=provider,
        client=client,
        model=model,
        batch_id=batch_id,
        batch_input=batch_input,
        prompt_condition=prompt_condition, 
        entities=entities,
        discovery_dir=discovery_dir,
        relation_system_prompt=(
            relation_system_prompt
        ),
        relation_max_output_tokens=(
            relation_max_output_tokens
        ),
        relationship_subject_batch_size=(
            relationship_subject_batch_size
        ),
        max_relationships_per_subject=(
            max_relationships_per_subject
        )
    )

    relation_finished_at = utcnow()

    relation_elapsed_seconds = float(
        relationship_discovery_metadata.get(
            "relationship_elapsed_seconds",
            0.0,
        )
    )

    (
        triples,
        relation_validation_metadata,
    ) = validate_relation_endpoints(
        entities=entities,
        triples=triples,
    )

    relation_ontology = {
        "triples": triples,
    }

    write_json(
        relation_ontology_path,
        relation_ontology,
    )

    batch_model_elapsed_seconds = (
        entity_elapsed_seconds
        + relation_elapsed_seconds
    )

    print(
        f"  Batch model elapsed: "
        f"{batch_model_elapsed_seconds:.2f} seconds"
    )

    print(
        f"  Relationship discovery elapsed: "
        f"{relation_elapsed_seconds:.2f} seconds"
    )

    relationship_pass_results = (
        relationship_discovery_metadata.get(
            "pass_results",
            [],
        )
    )

    relationship_raw_output_payload = {
        "relationship_subject_partitioned": (
            relationship_discovery_metadata.get(
                "relationship_subject_partitioned",
                False,
            )
        ),
        "relationship_subject_batch_size": (
            relationship_discovery_metadata.get(
                "relationship_subject_batch_size"
            )
        ),
        "pass_count": (
            relationship_discovery_metadata.get(
                "pass_count",
                0,
            )
        ),
        "passes": [
            {
                "pass_id": (
                    pass_result.get(
                        "pass_id"
                    )
                ),
                "pass_index": (
                    pass_result.get(
                        "pass_index"
                    )
                ),
                "target_subject": (
                    pass_result.get(
                        "target_subject"
                    )
                ),
                "triple_count": (
                    pass_result.get(
                        "triple_count",
                        0,
                    )
                ),
                "raw_response": (
                    pass_result.get(
                        "raw_text",
                        "",
                    )
                ),
                "valid_json": (
                    pass_result.get(
                        "valid_json",
                        False,
                    )
                ),
                "parse_error": (
                    pass_result.get(
                        "parse_error"
                    )
                ),
                "prompt_hash": (
                    pass_result.get(
                        "prompt_hash"
                    )
                ),
                "started_at_utc": (
                    pass_result.get(
                        "started_at_utc"
                    )
                ),
                "finished_at_utc": (
                    pass_result.get(
                        "finished_at_utc"
                    )
                ),
                "model_elapsed_seconds": (
                    pass_result.get(
                        "model_elapsed_seconds",
                        0.0,
                    )
                ),
            }
            for pass_result
            in relationship_pass_results
        ],
        "valid_json": all(
            bool(
                pass_result.get(
                    "valid_json",
                    False,
                )
            )
            for pass_result
            in relationship_pass_results
        ),
        "parse_errors": [
            pass_result.get(
                "parse_error"
            )
            for pass_result
            in relationship_pass_results
            if pass_result.get(
                "parse_error"
            )
        ],
        "raw_triple_count": (
            relationship_discovery_metadata.get(
                "raw_triple_count",
                0,
            )
        ),
        "merged_triple_count": (
            relationship_discovery_metadata.get(
                "merged_triple_count",
                0,
            )
        ),
        "duplicate_triple_count": (
            relationship_discovery_metadata.get(
                "duplicate_triple_count",
                0,
            )
        ),
        "duplicate_triple_rate": (
            relationship_discovery_metadata.get(
                "duplicate_triple_rate",
                0.0,
            )
        ),
    }

    write_json(
        relation_raw_output_path,
        relationship_raw_output_payload,
    )

    # =========================================================
    # COMBINE BOTH STAGES
    # =========================================================

    combined_payload = {
        "entities": entities,
        "triples": triples,
    }

    discovery_ontology = normalize_ontology_payload(
        combined_payload
    )

    write_json(
        discovery_ontology_path,
        discovery_ontology,
    )

    # =========================================================
    # BATCH METADATA
    # =========================================================

    relationship_pass_results = (
        relationship_discovery_metadata.get(
            "pass_results",
            [],
        )
    )

    relation_valid_json = all(
        bool(
            pass_result.get(
                "valid_json",
                False,
            )
        )
        for pass_result
        in relationship_pass_results
    )

    relation_parse_errors = [
        pass_result.get(
            "parse_error"
        )
        for pass_result
        in relationship_pass_results
        if pass_result.get(
            "parse_error"
        )
    ]

    relation_parse_error = (
        "; ".join(
            str(error)
            for error
            in relation_parse_errors
        )
        if relation_parse_errors
        else None
    )

    valid_json = (
        entity_valid_json
        and relation_valid_json
    )

    metadata = {
        "batch_id": batch_id,
        "discovery_id": batch_id,
        "provider": provider,
        "model": model,
        "notes": notes,
        "discovery_protocol_version": "v4.2_split_discovery",

        "entity_prompt_version": entity_prompt_version,
        "entity_system_prompt_path": str(
            entity_system_prompt_path
        ),
        "entity_system_prompt_hash": sha256_text(
            entity_system_prompt
        ),
        "entity_user_prompt_hash": sha256_text(
            entity_user_prompt
        ),
        "entity_max_output_tokens": entity_max_output_tokens,
        "entity_valid_json": entity_valid_json,
        "entity_checkpoint_reused": (
            entity_checkpoint_reused
        ),
        "entity_parse_error": entity_parse_error,
        "entity_started_at_utc": (
            entity_started_at.isoformat()
        ),
        "entity_finished_at_utc": (
            entity_finished_at.isoformat()
        ),
        "entity_model_elapsed_seconds": round(
            entity_elapsed_seconds,
            6,
        ),

        "relation_prompt_version": relation_prompt_version,
        "relation_system_prompt_path": str(
            relation_system_prompt_path
        ),
        "relation_system_prompt_hash": sha256_text(
            relation_system_prompt
        ),
        "relation_user_prompt_hashes": [
            pass_result.get(
                "prompt_hash"
            )
            for pass_result
            in relationship_pass_results
        ],
        "relation_max_output_tokens": (
            relation_max_output_tokens
        ),
        "relation_valid_json": relation_valid_json,
        "relation_parse_error": relation_parse_error,
        "relation_started_at_utc": (
            relation_started_at.isoformat()
        ),
        "relation_finished_at_utc": (
            relation_finished_at.isoformat()
        ),
        "relation_model_elapsed_seconds": round(
            relation_elapsed_seconds,
            6,
        ),

        "batch_model_elapsed_seconds": round(
            batch_model_elapsed_seconds,
            6,
        ),

        "input_hash": sha256_json(batch_input),
        "batch_input_path": str(batch_input_path),

        "entity_raw_output_path": str(
            entity_raw_output_path
        ),
        "entity_ontology_path": str(
            entity_ontology_path
        ),
        "relation_raw_output_path": str(
            relation_raw_output_path
        ),
        "relation_ontology_path": str(
            relation_ontology_path
        ),
        "discovery_ontology_path": str(
            discovery_ontology_path
        ),

        "valid_json": valid_json,
        "patent_count": batch_input.get(
            "patent_count",
            0,
        ),
        "patent_ids": batch_input.get(
            "patent_ids",
            [],
        ),
        "entity_count": len(
            discovery_ontology.get("entities", [])
        ),
        "triple_count": len(
            discovery_ontology.get("triples", [])
        ),
        "removed_invalid_endpoint_triple_count": (
            relation_validation_metadata[
                "removed_invalid_endpoint_triple_count"
            ]
        ),

        "removed_invalid_endpoint_triples": (
            relation_validation_metadata[
                "removed_invalid_endpoint_triples"
            ]
        ),
        "relationship_subject_partitioned": (
            relationship_discovery_metadata.get(
                "relationship_subject_partitioned",
                False,
            )
        ),

        "relationship_subject_batch_size": (
            relationship_discovery_metadata.get(
                "relationship_subject_batch_size"
            )
        ),

        "relationship_pass_count": (
            relationship_discovery_metadata.get(
                "pass_count",
                0,
            )
        ),

        "relationship_passes": (
            relationship_discovery_metadata.get(
                "passes",
                [],
            )
        ),

        "relationship_raw_triple_count": (
            relationship_discovery_metadata.get(
                "raw_triple_count",
                0,
            )
        ),

        "relationship_merged_triple_count": (
            relationship_discovery_metadata.get(
                "merged_triple_count",
                0,
            )
        ),

        "relationship_duplicate_triple_count": (
            relationship_discovery_metadata.get(
                "duplicate_triple_count",
                0,
            )
        ),

        "relationship_duplicate_triple_rate": (
            relationship_discovery_metadata.get(
                "duplicate_triple_rate",
                0.0,
            )
        ),

        "relationship_merged_triple_count": (
            len(triples)
        ),
    }

    write_json(
        metadata_path,
        metadata,
    )

    print(f"Completed {batch_id}")
    print(f"  patents:         {metadata['patent_count']}")
    print(f"  entities:        {metadata['entity_count']}")
    print(f"  triples:         {metadata['triple_count']}")
    print(
        f"  entity valid:    "
        f"{metadata['entity_valid_json']}"
    )
    print(
        f"  relation valid:  "
        f"{metadata['relation_valid_json']}"
    )

    removed_count = (
        relation_validation_metadata[
            "removed_invalid_endpoint_triple_count"
        ]
    )

    if removed_count:

        print(
            "  relationship endpoint "
            f"violations removed: "
            f"{removed_count}"
        )

    return {
        "discovery_id": batch_id,
        "batch_id": batch_id,
        "batch_input_path": str(batch_input_path),
        "entity_ontology_path": str(entity_ontology_path),
        "relation_ontology_path": str(
            relation_ontology_path
        ),
        "discovery_ontology_path": str(
            discovery_ontology_path
        ),
        "metadata_path": str(metadata_path),
        "ontology": discovery_ontology,
        "metadata": metadata,
    }

def load_completed_discovery_batch(
    *,
    output_dir: Path,
    batch_id: str,
    discovery_dir_name: str = "discovery_ontologies",
    input_dir_name: str = "corpus_input",
) -> Optional[dict[str, Any]]:
    """
    Load a fully completed discovery batch when its final
    ontology and metadata artifacts already exist.

    Returns None when the batch is incomplete.
    """

    discovery_dir = (
        output_dir
        / discovery_dir_name
    )

    input_dir = (
        output_dir
        / input_dir_name
    )

    discovery_ontology_path = (
        discovery_dir
        / f"{batch_id}_discovery_ontology.json"
    )

    metadata_path = (
        discovery_dir
        / f"{batch_id}_metadata.json"
    )

    batch_input_path = (
        input_dir
        / f"{batch_id}_input.json"
    )

    if not (
        discovery_ontology_path.exists()
        and metadata_path.exists()
        and batch_input_path.exists()
    ):
        return None

    discovery_ontology = load_json(
        discovery_ontology_path
    )

    metadata = load_json(
        metadata_path
    )

    if metadata.get("batch_id") != batch_id:
        raise RuntimeError(
            "Completed batch metadata does not match "
            f"expected batch ID {batch_id!r}: "
            f"{metadata_path}"
        )

    if not bool(
        metadata.get(
            "valid_json",
            False,
        )
    ):
        raise RuntimeError(
            "Existing completed batch metadata is not "
            f"marked valid: {metadata_path}"
        )

    return {
        "discovery_id": batch_id,
        "batch_id": batch_id,
        "batch_input_path": str(
            batch_input_path
        ),
        "entity_ontology_path": str(
            discovery_dir
            / f"{batch_id}_entity_ontology.json"
        ),
        "relation_ontology_path": str(
            discovery_dir
            / f"{batch_id}_relation_ontology.json"
        ),
        "discovery_ontology_path": str(
            discovery_ontology_path
        ),
        "metadata_path": str(
            metadata_path
        ),
        "ontology": discovery_ontology,
        "metadata": metadata,
    }

def run_all_discovery_batches(
        *,
        provider: str,
        client: Any,
        model: str,
        output_dir: Path,
        patent_batches: list[list[str]],
        patent_data_root: Path,
        claims_to_use: int,
        chunks_to_use: int,
        prompt_condition: str,
        entity_system_prompt: str,
        entity_system_prompt_path: Path,
        entity_prompt_version: str,
        relation_system_prompt: str,
        relation_system_prompt_path: Path,
        relation_prompt_version: str,
        entity_max_output_tokens: int,
        relation_max_output_tokens: int,
        notes: str,
    ) -> list[dict[str, Any]]:
        """
        Builds batch inputs and runs all two-stage discovery ontology calls.
        """
        discovery_results: list[dict[str, Any]] = []

        def _execute_item(_item):
            (idx, patent_ids) = _item
            batch_id = f"batch_{idx:03d}"

            completed_result = (
                load_completed_discovery_batch(
                    output_dir=output_dir,
                    batch_id=batch_id,
                )
            )

            if completed_result is not None:
                print()
                print(
                    f"Resume: reusing completed "
                    f"discovery batch {batch_id}"
                )

                print(
                    f"  entities: "
                    f"{completed_result['metadata'].get('entity_count', 0)}"
                )

                print(
                    f"  triples:  "
                    f"{completed_result['metadata'].get('triple_count', 0)}"
                )

                return completed_result

            print()
            print(
                f"Running two-stage discovery ontology induction "
                f"for {batch_id}"
            )

            batch_input = build_batch_input(
                batch_id=batch_id,
                patent_ids=patent_ids,
                patent_data_root=patent_data_root,
                claims_to_use=claims_to_use,
                chunks_to_use=chunks_to_use,
            )

            result = run_discovery_ontology_batch(
                client=client,
                provider=provider,
                model=model,
                notes=notes,
                batch_id=batch_id,
                batch_input=batch_input,
                output_dir=output_dir,

                prompt_condition=prompt_condition,
                entity_system_prompt=entity_system_prompt,
                entity_system_prompt_path=entity_system_prompt_path,
                entity_prompt_version=entity_prompt_version,

                relation_system_prompt=relation_system_prompt,
                relation_system_prompt_path=relation_system_prompt_path,
                relation_prompt_version=relation_prompt_version,

                entity_max_output_tokens=entity_max_output_tokens,
                relation_max_output_tokens=relation_max_output_tokens,
            )

            return result

        discovery_results = _execution_map(_execute_item, enumerate(patent_batches, start=1))

        return discovery_results

def run_all_document_discoveries(
    *,
    provider: str,
    client: Any,
    model: str,
    output_dir: Path,
    selected_patents: list[str],
    patent_data_root: Path,
    claims_to_use: int,
    chunks_to_use: int,
    prompt_condition: str,
    entity_system_prompt: str,
    entity_system_prompt_path: Path,
    entity_prompt_version: str,
    relation_system_prompt: str,
    relation_system_prompt_path: Path,
    relation_prompt_version: str,
    entity_max_output_tokens: int,
    relation_max_output_tokens: int,
    max_relationships_per_subject: int,
    relationship_subject_batch_size: int,
    notes: str,
) -> list[dict[str, Any]]:
    """
    Run two-stage ontology discovery independently
    for each patent.

    Each patent produces its own entity ontology,
    relationship ontology, combined discovery ontology,
    and metadata.

    Cross-document consolidation is intentionally
    deferred to a later deterministic stage.
    """

    discovery_results: list[
        dict[str, Any]
    ] = []

    patent_count = len(
        selected_patents
    )

    def _execute_item(_item):
        (idx, patent_id) = _item
        document_id = (
            f"document_{idx:03d}"
        )

        print()
        print(
            f"Running document-level two-stage "
            f"discovery for {document_id}"
        )
        print(
            f"  patent: "
            f"{patent_id}"
        )
        print(
            f"  document: "
            f"{idx}/{patent_count}"
        )

        document_input = build_batch_input(
            batch_id=document_id,
            patent_ids=[patent_id],
            patent_data_root=patent_data_root,
            claims_to_use=claims_to_use,
            chunks_to_use=chunks_to_use,
        )

        result = (
            run_discovery_ontology_batch(
                provider=provider,
                client=client,
                model=model,
                notes=notes,
                batch_id=document_id,
                batch_input=document_input,
                output_dir=output_dir,

                prompt_condition=prompt_condition,
                entity_system_prompt=(
                    entity_system_prompt
                ),
                entity_system_prompt_path=(
                    entity_system_prompt_path
                ),
                entity_prompt_version=(
                    entity_prompt_version
                ),

                relation_system_prompt=(
                    relation_system_prompt
                ),
                relation_system_prompt_path=(
                    relation_system_prompt_path
                ),
                relation_prompt_version=(
                    relation_prompt_version
                ),

                entity_max_output_tokens=(
                    entity_max_output_tokens
                ),
                relation_max_output_tokens=(
                    relation_max_output_tokens
                ),

                input_dir_name=(
                    "document_input"
                ),
                discovery_dir_name=(
                    "document_discovery"
                ),
                relationship_subject_batch_size=(
                    relationship_subject_batch_size
                ),
                max_relationships_per_subject=(
                    max_relationships_per_subject
                )
            )
        )

        # Add document-level provenance without
        # changing the standard discovery-result
        # structure used downstream.
        result["document_id"] = (
            document_id
        )

        result["patent_id"] = (
            patent_id
        )

        result["discovery_stage"] = (
            "document"
        )

        result_metadata = (
            result.setdefault(
                "metadata",
                {},
            )
        )

        result_metadata[
            "discovery_stage"
        ] = "document"

        result_metadata[
            "document_id"
        ] = document_id

        result_metadata[
            "source_patent_id"
        ] = patent_id

        return result

    discovery_results = _execution_map(_execute_item, enumerate(selected_patents, start=1))

    return discovery_results

def build_document_subontologies(
    *,
    document_results: list[dict[str, Any]],
    output_dir: Path,
    subontology_size: int,
) -> list[dict[str, Any]]:
    """
    Deterministically consolidate document-level
    discovery ontologies into intermediate
    sub-ontologies.

    No LLM calls occur in this stage.
    """

    subontology_dir = (
        output_dir
        / "subontologies"
    )

    subontology_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    subontology_results: list[
        dict[str, Any]
    ] = []

    document_count = len(
        document_results
    )

    for start_idx in range(
        0,
        document_count,
        subontology_size,
    ):
        group = document_results[
            start_idx:
            start_idx + subontology_size
        ]

        subontology_number = (
            len(subontology_results)
            + 1
        )

        subontology_id = (
            f"subontology_"
            f"{subontology_number:03d}"
        )

        print()
        print(
            f"Building {subontology_id}"
        )
        print(
            f"  source documents: "
            f"{len(group)}"
        )

        (
            consolidated_ontology,
            consolidation_metadata,
        ) = consolidate_discovery_ontologies(
            [
                result.get(
                    "ontology",
                    {
                        "entities": [],
                        "triples": [],
                    },
                )
                for result in group
            ]
        )

        source_document_ids = [
            str(
                result.get(
                    "document_id",
                    result.get(
                        "discovery_id",
                        result.get(
                            "batch_id",
                            "",
                        ),
                    ),
                )
            )
            for result in group
        ]

        source_patent_ids = sorted(
            {
                patent_id
                for result in group
                for patent_id in (
                    result.get(
                        "patent_ids",
                        [],
                    )
                    or (
                        [
                            result["patent_id"]
                        ]
                        if result.get(
                            "patent_id"
                        )
                        else []
                    )
                )
            }
        )

        metadata = {
            "stage": (
                "subontology_consolidation"
            ),
            "subontology_id": (
                subontology_id
            ),
            "source_document_count": (
                len(group)
            ),
            "source_document_ids": (
                source_document_ids
            ),
            "source_patent_count": (
                len(source_patent_ids)
            ),
            "source_patent_ids": (
                source_patent_ids
            ),
            "entity_count": len(
                consolidated_ontology.get(
                    "entities",
                    [],
                )
            ),
            "triple_count": len(
                consolidated_ontology.get(
                    "triples",
                    [],
                )
            ),
            "consolidation": (
                consolidation_metadata
            ),
            "patent_count": (
                len(source_patent_ids)
            ),
            "patent_ids": (
                source_patent_ids
            ),
        }

        ontology_path = (
            subontology_dir
            / (
                f"{subontology_id}"
                "_ontology.json"
            )
        )

        metadata_path = (
            subontology_dir
            / (
                f"{subontology_id}"
                "_metadata.json"
            )
        )

        write_json(
            ontology_path,
            consolidated_ontology,
        )

        write_json(
            metadata_path,
            metadata,
        )

        result = {
            "discovery_id": (
                subontology_id
            ),
            "batch_id": (
                subontology_id
            ),
            "subontology_id": (
                subontology_id
            ),
            "patent_ids": (
                source_patent_ids
            ),
            "ontology": (
                consolidated_ontology
            ),
            "metadata": (
                metadata
            ),
            "ontology_path": str(
                ontology_path
            ),
            "metadata_path": str(
                metadata_path
            ),
            "valid_json": True,
        }

        subontology_results.append(
            result
        )

        print(
            f"  entities: "
            f"{metadata['entity_count']}"
        )
        print(
            f"  triples:  "
            f"{metadata['triple_count']}"
        )

    return subontology_results

def build_corpus_ontology_from_subontologies(
    *,
    subontology_results: list[
        dict[str, Any]
    ],
    output_dir: Path,
) -> dict[str, Any]:
    """
    Deterministically merge all sub-ontologies into
    one corpus-level discovery ontology.

    No LLM calls occur in this stage.
    """

    merged_dir = (
        output_dir
        / "merged_ontology"
    )

    merged_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "Building corpus-level "
        "deterministic ontology"
    )
    print(
        f"  sub-ontologies: "
        f"{len(subontology_results)}"
    )

    (
        consolidated_ontology,
        consolidation_metadata,
    ) = consolidate_discovery_ontologies(
        [
            result.get(
                "ontology",
                {
                    "entities": [],
                    "triples": [],
                },
            )
            for result in subontology_results
        ]
    )

    source_patent_ids = sorted(
        {
            patent_id
            for result
            in subontology_results
            for patent_id
            in result.get(
                "patent_ids",
                [],
            )
        }
    )

    metadata = {
        "stage": (
            "corpus_deterministic_consolidation"
        ),
        "source_subontology_count": (
            len(subontology_results)
        ),
        "source_subontology_ids": [
            result.get(
                "subontology_id",
                result.get(
                    "discovery_id",
                    "",
                ),
            )
            for result
            in subontology_results
        ],
        "source_patent_count": (
            len(source_patent_ids)
        ),
        "source_patent_ids": (
            source_patent_ids
        ),
        "entity_count": len(
            consolidated_ontology.get(
                "entities",
                [],
            )
        ),
        "triple_count": len(
            consolidated_ontology.get(
                "triples",
                [],
            )
        ),
        "consolidation": (
            consolidation_metadata
        ),
        "patent_count": (
            len(source_patent_ids)
        ),
        "patent_ids": (
            source_patent_ids
        ),
    }

    ontology_path = (
        merged_dir
        / "corpus_discovery_ontology.json"
    )

    metadata_path = (
        merged_dir
        / "corpus_discovery_metadata.json"
    )

    write_json(
        ontology_path,
        consolidated_ontology,
    )

    write_json(
        metadata_path,
        metadata,
    )

    return {
        "discovery_id": (
            "corpus_discovery"
        ),
        "batch_id": (
            "corpus_discovery"
        ),
        "patent_ids": (
            source_patent_ids
        ),
        "ontology": (
            consolidated_ontology
        ),
        "metadata": (
            metadata
        ),
        "ontology_path": str(
            ontology_path
        ),
        "metadata_path": str(
            metadata_path
        ),
        "valid_json": True,
    }

# =========================================================
# Ontology curation
# =========================================================

def build_curation_input(
    discovery_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a compact curation input from discovery ontology results.

    Keeps batch IDs and discovery ontology payloads together so evidence
    provenance is not lost during merging.
    """
    discovery_ontologies = []

    for result in discovery_results:
        discovery_ontologies.append({
            "batch_id": result.get("batch_id", ""),
            "metadata": {
                "patent_count": result.get("metadata", {}).get("patent_count", 0),
                "patent_ids": result.get("metadata", {}).get("patent_ids", []),
                "entity_count": result.get("metadata", {}).get("entity_count", 0),
                "triple_count": result.get("metadata", {}).get("triple_count", 0),
            },
            "ontology": result.get("ontology", {"entities": [], "triples": []}),
        })

    return {
        "discovery_ontology_count": len(discovery_ontologies),
        "discovery_ontologies": discovery_ontologies,
    }

# =========================================================
# Discovery stage diagnostics
# =========================================================

def build_discovery_stage_summary(
    discovery_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Summarize the ontology induction behavior before the curation call.

    The summary describes:
      - total and average entity/triple counts
      - unique normalized entities
      - entity overlap across batches
      - relation frequencies
      - entity support by batch and patent
      - duplicate/canonicalization candidates

    This is a diagnostic artifact only. It does not modify the curation input.
    """
    batch_rows: list[dict[str, Any]] = []

    entity_occurrence_counter: Counter[str] = Counter()
    entity_batch_support: dict[str, set[str]] = defaultdict(set)
    entity_patent_support: dict[str, set[str]] = defaultdict(set)
    entity_variants: dict[str, set[str]] = defaultdict(set)

    relation_counter: Counter[str] = Counter()
    relation_batch_support: dict[str, set[str]] = defaultdict(set)

    triple_occurrence_counter: Counter[tuple[str, str, str]] = Counter()
    triple_batch_support: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    entity_total = 0
    triple_total = 0

    for result in discovery_results:
        batch_id = str(result.get("batch_id", "")).strip()
        ontology = result.get("ontology", {}) or {}
        metadata = result.get("metadata", {}) or {}

        entities = ontology.get("entities", []) or []
        triples = ontology.get("triples", []) or []

        entity_total += len(entities)
        triple_total += len(triples)

        batch_rows.append({
            "batch_id": batch_id,
            "patent_count": metadata.get("patent_count", 0),
            "patent_ids": metadata.get("patent_ids", []),
            "entity_count": len(entities),
            "triple_count": len(triples),
            "valid_json": metadata.get("valid_json", False),
        })

        for entity in entities:
            if not isinstance(entity, dict):
                continue

            raw_name = str(entity.get("name", "")).strip()
            normalized_name = normalize_name(raw_name)

            if not normalized_name:
                continue

            entity_occurrence_counter[normalized_name] += 1
            entity_batch_support[normalized_name].add(batch_id)
            entity_variants[normalized_name].add(raw_name)

            supporting_patents = entity.get("supporting_patents", []) or []

            if isinstance(supporting_patents, list):
                for patent_id in supporting_patents:
                    patent_id = str(patent_id).strip()
                    if patent_id:
                        entity_patent_support[normalized_name].add(patent_id)

        for triple in triples:
            if not isinstance(triple, dict):
                continue

            raw_subject = str(triple.get("subject", "")).strip()
            raw_relation = str(triple.get("relation", "")).strip()
            raw_object = str(triple.get("object", "")).strip()

            subject = normalize_name(raw_subject)
            relation = normalize_name(raw_relation)
            obj = normalize_name(raw_object)

            if relation:
                relation_counter[relation] += 1
                relation_batch_support[relation].add(batch_id)

            if subject and relation and obj:
                key = (subject, relation, obj)
                triple_occurrence_counter[key] += 1
                triple_batch_support[key].add(batch_id)

    discovery_count = len(discovery_results)

    unique_entity_count = len(entity_occurrence_counter)
    unique_triple_count = len(triple_occurrence_counter)

    entities_in_multiple_batches = sum(
        1
        for batches in entity_batch_support.values()
        if len(batches) >= 2
    )

    entities_in_all_batches = sum(
        1
        for batches in entity_batch_support.values()
        if discovery_count > 0 and len(batches) == discovery_count
    )

    triples_in_multiple_batches = sum(
        1
        for batches in triple_batch_support.values()
        if len(batches) >= 2
    )

    duplicate_entity_occurrences = max(entity_total - unique_entity_count, 0)
    duplicate_triple_occurrences = max(triple_total - unique_triple_count, 0)

    entity_duplicate_rate = (
        duplicate_entity_occurrences / entity_total
        if entity_total
        else 0.0
    )

    triple_duplicate_rate = (
        duplicate_triple_occurrences / triple_total
        if triple_total
        else 0.0
    )

    top_entities = []

    for normalized_name, occurrence_count in entity_occurrence_counter.most_common(50):
        variants = sorted(entity_variants.get(normalized_name, set()))
        batches = sorted(entity_batch_support.get(normalized_name, set()))
        patents = sorted(entity_patent_support.get(normalized_name, set()))

        top_entities.append({
            "normalized_name": normalized_name,
            "preferred_display_name": variants[0] if variants else normalized_name,
            "variants": variants,
            "occurrence_count": occurrence_count,
            "batch_support_count": len(batches),
            "supporting_batches": batches,
            "patent_support_count": len(patents),
            "supporting_patents": patents,
        })

    top_relations = [
        {
            "relation": relation,
            "occurrence_count": count,
            "batch_support_count": len(
                relation_batch_support.get(relation, set())
            ),
            "supporting_batches": sorted(
                relation_batch_support.get(relation, set())
            ),
        }
        for relation, count in relation_counter.most_common()
    ]

    top_triples = []

    for key, occurrence_count in triple_occurrence_counter.most_common(50):
        subject, relation, obj = key
        batches = sorted(triple_batch_support.get(key, set()))

        top_triples.append({
            "subject": subject,
            "relation": relation,
            "object": obj,
            "occurrence_count": occurrence_count,
            "batch_support_count": len(batches),
            "supporting_batches": batches,
        })

    duplicate_candidates = []

    for normalized_name, variants in sorted(entity_variants.items()):
        sorted_variants = sorted(variants)

        if len(sorted_variants) > 1:
            duplicate_candidates.append({
                "normalized_name": normalized_name,
                "variants": sorted_variants,
                "variant_count": len(sorted_variants),
                "occurrence_count": entity_occurrence_counter[normalized_name],
                "batch_support_count": len(
                    entity_batch_support.get(normalized_name, set())
                ),
            })

    summary = {
        "discovery_ontology_count": discovery_count,
        "entity_total": entity_total,
        "unique_entity_count": unique_entity_count,
        "duplicate_entity_occurrences": duplicate_entity_occurrences,
        "entity_duplicate_rate": round(entity_duplicate_rate, 6),
        "entities_in_multiple_batches": entities_in_multiple_batches,
        "entities_in_all_batches": entities_in_all_batches,
        "average_entities_per_batch": round(
            entity_total / discovery_count,
            6,
        ) if discovery_count else 0.0,
        "triple_total": triple_total,
        "unique_triple_count": unique_triple_count,
        "duplicate_triple_occurrences": duplicate_triple_occurrences,
        "triple_duplicate_rate": round(triple_duplicate_rate, 6),
        "triples_in_multiple_batches": triples_in_multiple_batches,
        "average_triples_per_batch": round(
            triple_total / discovery_count,
            6,
        ) if discovery_count else 0.0,
        "unique_relation_count": len(relation_counter),
        "batches": batch_rows,
        "top_entities": top_entities,
        "top_relations": top_relations,
        "top_triples": top_triples,
        "duplicate_candidates": duplicate_candidates,
    }

    return summary

def write_discovery_stage_summary(
    *,
    output_dir: Path,
    discovery_results: list[dict[str, Any]],
    filename: str = (
        "discovery_stage_summary.json"
    ),
) -> tuple[Path, dict[str, Any]]:
    """
    Build and write analysis/discovery_stage_summary.json.
    """
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summary = build_discovery_stage_summary(discovery_results)
    summary_path = analysis_dir / filename

    write_json(summary_path, summary)

    print()
    print("Merge input summary")
    print("-------------------")
    print(f"  discovery ontologies:        {summary['discovery_ontology_count']}")
    print(f"  total entities:            {summary['entity_total']}")
    print(f"  unique entities:           {summary['unique_entity_count']}")
    print(f"  entities in 2+ batches:    {summary['entities_in_multiple_batches']}")
    print(f"  entities in all batches:   {summary['entities_in_all_batches']}")
    print(f"  entity duplicate rate:     {summary['entity_duplicate_rate']:.3f}")
    print(f"  total triples:             {summary['triple_total']}")
    print(f"  unique triples:            {summary['unique_triple_count']}")
    print(f"  triples in 2+ batches:     {summary['triples_in_multiple_batches']}")
    print(f"  triple duplicate rate:     {summary['triple_duplicate_rate']:.3f}")
    print(f"  unique relations:          {summary['unique_relation_count']}")
    print(f"  summary file:              {summary_path}")

    return summary_path, summary

# =========================================================
# Curation stage diagnostics
# =========================================================

def collect_discovery_entity_records(
    discovery_results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Collect normalized entity records across all discovery ontologies.

    Returns:
      normalized entity name -> summary record
    """
    records: dict[str, dict[str, Any]] = {}

    for result in discovery_results:
        batch_id = str(result.get("batch_id", "")).strip()
        ontology = result.get("ontology", {}) or {}

        for entity in ontology.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue

            raw_name = str(entity.get("name", "")).strip()
            normalized_name = normalize_name(raw_name)

            if not normalized_name:
                continue

            record = records.setdefault(
                normalized_name,
                {
                    "normalized_name": normalized_name,
                    "variants": set(),
                    "supporting_batches": set(),
                    "supporting_patents": set(),
                    "evidence_items": [],
                    "class_ids": set(),
                    "occurrence_count": 0,
                },
            )

            record["variants"].add(raw_name)
            record["supporting_batches"].add(batch_id)
            record["occurrence_count"] += 1

            class_id = str(entity.get("class_id", "")).strip()
            if class_id:
                record["class_ids"].add(class_id)

            patents = entity.get("supporting_patents", []) or []
            if isinstance(patents, list):
                record["supporting_patents"].update(
                    str(p).strip()
                    for p in patents
                    if str(p).strip()
                )

            evidence = entity.get("evidence", []) or []
            if isinstance(evidence, list):
                record["evidence_items"].extend(
                    item for item in evidence if isinstance(item, dict)
                )

    return records


def collect_final_entity_records(
    curated_ontology: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Collect normalized entity records from the final curationd ontology.
    """
    records: dict[str, dict[str, Any]] = {}

    for entity in curated_ontology.get("entities", []) or []:
        if not isinstance(entity, dict):
            continue

        raw_name = str(entity.get("name", "")).strip()
        normalized_name = normalize_name(raw_name)

        if not normalized_name:
            continue

        patents = entity.get("supporting_patents", []) or []
        evidence = entity.get("evidence", []) or []

        records[normalized_name] = {
            "normalized_name": normalized_name,
            "name": raw_name,
            "class_id": str(entity.get("class_id", "")).strip(),
            "definition": str(entity.get("definition", "")).strip(),
            "supporting_patents": sorted({
                str(p).strip()
                for p in patents
                if str(p).strip()
            }) if isinstance(patents, list) else [],
            "evidence_count_declared": int(entity.get("evidence_count", 0) or 0),
            "evidence_item_count": (
                len(evidence) if isinstance(evidence, list) else 0
            ),
        }

    return records

def find_likely_curation_target(
    removed_name: str,
    final_names: set[str],
) -> str:
    """
    Find a conservative lexical curation candidate.

    Examples:
      semiconductor wafer -> wafer
      inspection apparatus -> inspection tool may NOT be found here,
      because that requires semantic normalization rather than containment.
    """
    removed_tokens = set(removed_name.split())

    candidates: list[tuple[int, str]] = []

    for final_name in final_names:
        final_tokens = set(final_name.split())

        if not final_tokens:
            continue

        if final_tokens.issubset(removed_tokens):
            candidates.append((len(final_tokens), final_name))
        elif removed_tokens.issubset(final_tokens):
            candidates.append((len(removed_tokens), final_name))

    if not candidates:
        return ""

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][1]

def build_curation_effect_summary(
    *,
    discovery_results: list[dict[str, Any]],
    discovery_stage_summary: dict[str, Any],
    curated_ontology: dict[str, Any],
) -> dict[str, Any]:
    """
    Describe how the curation stage transformed the discovery ontologies.

    Entity outcomes:
      - retained_exact: normalized entity exists before and after curation
      - likely_curationd: removed entity has a conservative lexical target
      - removed: no matching final entity or likely curation target
      - added_by_curation: final entity did not exist by normalized name
        in the discovery ontologies

    'Likely curationd' is diagnostic, not a definitive semantic judgment.
    """
    discovery_records = collect_discovery_entity_records(discovery_results)
    final_records = collect_final_entity_records(curated_ontology)

    discovery_names = set(discovery_records)
    final_names = set(final_records)

    retained_names = sorted(discovery_names & final_names)
    removed_names = sorted(discovery_names - final_names)
    added_names = sorted(final_names - discovery_names)

    retained_entities: list[dict[str, Any]] = []
    likely_merged_entities: list[dict[str, Any]] = []
    removed_entities: list[dict[str, Any]] = []
    added_entities: list[dict[str, Any]] = []

    for name in retained_names:
        discovery = discovery_records[name]
        final = final_records[name]

        retained_entities.append({
            "normalized_name": name,
            "discovery_variants": sorted(discovery["variants"]),
            "final_name": final["name"],
            "discovery_occurrence_count": discovery["occurrence_count"],
            "discovery_batch_support_count": len(
                discovery["supporting_batches"]
            ),
            "discovery_patent_support_count": len(
                discovery["supporting_patents"]
            ),
            "final_patent_support_count": len(
                final["supporting_patents"]
            ),
            "discovery_evidence_item_count": len(
                discovery["evidence_items"]
            ),
            "final_evidence_item_count": final["evidence_item_count"],
        })

    for name in removed_names:
        discovery = discovery_records[name]
        target = find_likely_curation_target(name, final_names)

        row = {
            "normalized_name": name,
            "discovery_variants": sorted(discovery["variants"]),
            "discovery_occurrence_count": discovery["occurrence_count"],
            "batch_support_count": len(discovery["supporting_batches"]),
            "supporting_batches": sorted(
                discovery["supporting_batches"]
            ),
            "patent_support_count": len(
                discovery["supporting_patents"]
            ),
            "supporting_patents": sorted(
                discovery["supporting_patents"]
            ),
            "class_ids": sorted(discovery["class_ids"]),
        }

        if target:
            likely_merged_entities.append({
                **row,
                "likely_curation_target": target,
                "target_final_name": final_records[target]["name"],
                "match_basis": "normalized token containment",
            })
        else:
            removed_entities.append(row)

    for name in added_names:
        final = final_records[name]

        added_entities.append({
            "normalized_name": name,
            "final_name": final["name"],
            "class_id": final["class_id"],
            "patent_support_count": len(
                final["supporting_patents"]
            ),
            "supporting_patents": final["supporting_patents"],
            "evidence_item_count": final["evidence_item_count"],
            "interpretation": (
                "Canonical name introduced during curation or concept "
                "not present by the same normalized name in discovery outputs."
            ),
        })

    final_triples = curated_ontology.get("triples", []) or []

    final_triple_keys = {
        (
            normalize_name(t.get("subject", "")),
            normalize_name(t.get("relation", "")),
            normalize_name(t.get("object", "")),
        )
        for t in final_triples
        if (
            isinstance(t, dict)
            and normalize_name(t.get("subject", ""))
            and normalize_name(t.get("relation", ""))
            and normalize_name(t.get("object", ""))
        )
    }

    final_relations = {
        key[1] for key in final_triple_keys
    }

    discovery_entity_total = int(
        discovery_stage_summary.get("entity_total", 0)
    )
    discovery_unique_entities = int(
        discovery_stage_summary.get("unique_entity_count", 0)
    )
    discovery_triple_total = int(
        discovery_stage_summary.get("triple_total", 0)
    )
    discovery_unique_triples = int(
        discovery_stage_summary.get("unique_triple_count", 0)
    )

    final_entity_count = len(
        curated_ontology.get("entities", []) or []
    )
    final_unique_entity_count = len(final_records)
    final_triple_count = len(final_triples)
    final_unique_triple_count = len(final_triple_keys)

    return {
        "summary": {
            "discovery_entity_total": discovery_entity_total,
            "discovery_unique_entity_count": discovery_unique_entities,
            "final_entity_count": final_entity_count,
            "final_unique_entity_count": final_unique_entity_count,
            "retained_exact_count": len(retained_entities),
            "likely_merged_count": len(likely_merged_entities),
            "removed_count": len(removed_entities),
            "added_by_curation_count": len(added_entities),
            "entity_retention_ratio_from_raw": round(
                final_entity_count / discovery_entity_total,
                6,
            ) if discovery_entity_total else 0.0,
            "entity_retention_ratio_from_unique": round(
                final_unique_entity_count / discovery_unique_entities,
                6,
            ) if discovery_unique_entities else 0.0,
            "discovery_triple_total": discovery_triple_total,
            "discovery_unique_triple_count": discovery_unique_triples,
            "final_triple_count": final_triple_count,
            "final_unique_triple_count": final_unique_triple_count,
            "triple_retention_ratio_from_raw": round(
                final_triple_count / discovery_triple_total,
                6,
            ) if discovery_triple_total else 0.0,
            "triple_retention_ratio_from_unique": round(
                final_unique_triple_count / discovery_unique_triples,
                6,
            ) if discovery_unique_triples else 0.0,
            "discovery_unique_relation_count": int(
                discovery_stage_summary.get(
                    "unique_relation_count",
                    0,
                )
            ),
            "final_unique_relation_count": len(final_relations),
        },
        "retained_entities": retained_entities,
        "likely_merged_entities": likely_merged_entities,
        "removed_entities": removed_entities,
        "added_by_curation_entities": added_entities,
        "notes": [
            "Retained entities use exact normalized-name matching.",
            "Likely curated entities use conservative token-containment matching.",
            "Added-by-curation entities may be valid canonical names introduced during curation they are not automatically errors.",
            "Removed entities require manual review to distinguish appropriate pruning from excessive compression.",
        ],
    }

def write_curation_effect_summary(
    *,
    output_dir: Path,
    discovery_results: list[dict[str, Any]],
    discovery_stage_summary: dict[str, Any],
    curated_ontology: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    result = build_curation_effect_summary(
        discovery_results=discovery_results,
        discovery_stage_summary=discovery_stage_summary,
        curated_ontology=curated_ontology,
    )

    path = analysis_dir / "curation_effect_summary.json"
    write_json(path, result)

    summary = result["summary"]

    print()
    print("Merge effect summary")
    print("--------------------")
    print(
        f"  entities:      "
        f"{summary['discovery_entity_total']} raw / "
        f"{summary['discovery_unique_entity_count']} unique "
        f"-> {summary['final_entity_count']} final"
    )
    print(f"  retained exact: {summary['retained_exact_count']}")
    print(f"  likely curationd:  {summary['likely_merged_count']}")
    print(f"  removed:        {summary['removed_count']}")
    print(f"  added by curation: {summary['added_by_curation_count']}")
    print(
        f"  triples:       "
        f"{summary['discovery_triple_total']} raw / "
        f"{summary['discovery_unique_triple_count']} unique "
        f"-> {summary['final_triple_count']} final"
    )
    print(
        f"  relations:     "
        f"{summary['discovery_unique_relation_count']} "
        f"-> {summary['final_unique_relation_count']}"
    )
    print(f"  summary file:  {path}")

    return path, result

def _prepare_curation_inputs(
    *,
    discovery_results: list[dict[str, Any]],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """
    Build deterministic inputs for semantic refinement.

    Returns:
      curation_input
      consolidated_ontology
      consolidation_metadata
      refinement_input
    """
    curation_input = build_curation_input(
        discovery_results
    )

    discovery_ontologies = [
        item["ontology"]
        for item in curation_input.get(
            "discovery_ontologies",
            [],
        )
    ]

    (
        consolidated_ontology,
        consolidation_metadata,
    ) = consolidate_discovery_ontologies(
        discovery_ontologies
    )

    refinement_input = build_refinement_input(
        consolidated_ontology
    )

    return (
        curation_input,
        consolidated_ontology,
        consolidation_metadata,
        refinement_input,
    )

def _build_entity_refinement_schema(schema_name: str) -> dict[str, Any]:
    schema = build_semantic_refinement_response_schema(schema_name)
    root = schema["schema"]
    root["properties"] = {"entities": root["properties"]["entities"]}
    root["required"] = ["entities"]
    return schema


def _build_partitioned_entity_refinement_schema(schema_name: str) -> dict[str, Any]:
    """Entity refinement schema with explicit, auditable removals."""
    schema = _build_entity_refinement_schema(schema_name)
    root = schema["schema"]
    root["properties"]["removed_source_entity_ids"] = {
        "type": "array", "items": {"type": "string"}
    }
    root["required"] = ["entities", "removed_source_entity_ids"]
    return schema


def _build_partitioned_entity_prompt(
    *, entities: list[dict[str, Any]], partition_index: int, partition_count: int,
) -> str:
    payload = {
        "partition_index": partition_index,
        "partition_count": partition_count,
        "entity_count": len(entities),
        "entities": entities,
    }
    return f"""
You are performing one deterministic partition of corpus-level ENTITY semantic refinement.
You MAY merge synonymous entities, improve canonical names, and improve definitions.
You MAY omit an input entity only when redundant, unsupported, or semantically subsumed;
every omitted input must be listed by its exact source_entity_id in
removed_source_entity_ids. Do not invent entities, concepts, definitions, or source IDs.

Every returned entity MUST contain one or more source_entity_ids copied exactly from this
partition. If inputs are merged, include every contributing source ID. A source ID may
appear in exactly one returned entity or in removed_source_entity_ids, never both.
Return ONLY JSON matching the required schema.

ENTITY PARTITION
================
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def _validate_entity_partition_coverage(
    *, payload: dict[str, Any], input_entities: list[dict[str, Any]], partition_label: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Require a complete, one-to-one disposition of every partition source ID."""
    expected = [str(e.get("source_entity_id", "")).strip() for e in input_entities]
    if any(not value for value in expected) or len(expected) != len(set(expected)):
        raise RuntimeError(f"{partition_label}: input source_entity_id values are missing or duplicated.")
    retained: list[str] = []
    entities = payload.get("entities", [])
    removed = [str(v).strip() for v in payload.get("removed_source_entity_ids", []) or []]
    for entity in entities:
        ids = [str(v).strip() for v in entity.get("source_entity_ids", []) or []]
        if not ids:
            raise RuntimeError(f"{partition_label}: returned entity has no source IDs.")
        retained.extend(ids)
    all_dispositions = retained + removed
    disposition_counts = Counter(all_dispositions)
    duplicates = sorted(v for v, count in disposition_counts.items() if count > 1)
    unknown = sorted(set(all_dispositions) - set(expected))
    missing = sorted(set(expected) - set(all_dispositions))
    if duplicates or unknown or missing:
        raise RuntimeError(
            f"{partition_label}: source-ID coverage validation failed; "
            f"missing={missing[:20]}, unknown={unknown[:20]}, duplicate={duplicates[:20]}"
        )
    return entities, sorted(removed)


def _reconcile_partition_entities(
    entities: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge cross-partition canonical names with identical normalized keys."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        key = normalize_entity_key(entity.get("name", ""))
        if not key:
            raise RuntimeError("Entity curation returned a blank canonical name.")
        grouped.setdefault(key, []).append(entity)
    reconciled = []
    merges = []
    for key in sorted(grouped):
        group = grouped[key]
        names = sorted({str(e.get("name", "")).strip() for e in group}, key=lambda x: (x.casefold(), x))
        # Stable choice independent of partition completion order.
        canonical_name = names[0]
        class_ids = sorted({str(e.get("class_id", "")).strip() for e in group if str(e.get("class_id", "")).strip()})
        definitions = sorted({str(e.get("definition", "")).strip() for e in group if str(e.get("definition", "")).strip()}, key=lambda x: (x.casefold(), x))
        source_ids = sorted({str(v).strip() for e in group for v in e.get("source_entity_ids", []) or [] if str(v).strip()})
        reconciled.append({
            "name": canonical_name,
            "class_id": class_ids[0] if class_ids else "",
            "definition": definitions[0] if definitions else "",
            "source_entity_ids": source_ids,
        })
        if len(group) > 1:
            merges.append({"normalized_key": key, "source_names": names, "canonical_name": canonical_name, "source_entity_ids": source_ids})
    return reconciled, {"strategy": "normalized_name_key", "cross_partition_merge_count": len(merges), "merges": merges}


def _build_triple_refinement_schema(schema_name: str) -> dict[str, Any]:
    schema = build_semantic_refinement_response_schema(schema_name)
    root = schema["schema"]
    root["properties"] = {"triples": root["properties"]["triples"]}
    root["required"] = ["triples"]
    return schema


def _build_entity_refinement_prompt(*, entities: list[dict[str, Any]]) -> str:
    payload = {"entity_count": len(entities), "entities": entities}
    return f"""
You are performing the ENTITY phase of semantic refinement of a consolidated ontology.

The ontology has already undergone deterministic consolidation. Patent provenance and
full evidence are preserved outside this refinement process.

You MAY merge synonymous entities, improve canonical names, improve definitions, and
remove entities only when redundant, unsupported, or semantically subsumed.

You MUST NOT invent entities, concepts, definitions, or source IDs.

Every returned entity MUST contain at least one source_entity_id copied exactly from
this input. If multiple input entities are merged, source_entity_ids MUST contain every
input entity ID contributing to the merged entity. Every input entity that remains
semantically represented MUST therefore be traceable to exactly one returned canonical
entity. Never place the same source_entity_id in more than one returned entity.

Return ONLY the entity refinement JSON matching the required schema.

ENTITIES TO REFINE
==================
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def _build_entity_conflict_repair_schema(schema_name: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "resolutions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_entity_id": {"type": "string"},
                            "selected_canonical_name": {"type": "string"},
                        },
                        "required": [
                            "source_entity_id",
                            "selected_canonical_name",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["resolutions"],
            "additionalProperties": False,
        },
    }


def _build_entity_conflict_repair_prompt(
    *, conflicts: list[dict[str, Any]],
) -> str:
    return f"""
You are repairing a lineage-assignment conflict produced during ontology entity refinement.

For each source_entity_id below, the prior refinement assigned the SAME source entity to
multiple canonical entities. A source entity may contribute to exactly ONE canonical entity.

Select exactly one of the listed candidate canonical entities for each conflict. Base the
decision only on the original source entity and the candidate canonical entities supplied.
Do not invent, rename, merge, or otherwise modify any entity. The value of
selected_canonical_name MUST exactly match one candidate name listed for that source ID.
Return exactly one resolution for every source_entity_id and no others.

Return ONLY JSON matching the required schema.

CONFLICTS TO REPAIR
===================
{json.dumps({"conflicts": conflicts}, ensure_ascii=False, indent=2)}
""".strip()


def _repair_duplicate_entity_source_assignments(
    *, provider: str, client: Any, model: str, system_prompt: str,
    semantic_entities: list[dict[str, Any]],
    input_entities: list[dict[str, Any]],
    duplicate_source_ids: list[str],
    max_output_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve only duplicate source-ID lineage assignments with a bounded LLM call."""
    duplicate_ids = sorted(set(duplicate_source_ids))
    input_by_id = {
        str(e.get("source_entity_id", "")).strip(): e
        for e in input_entities
        if str(e.get("source_entity_id", "")).strip()
    }

    conflicts: list[dict[str, Any]] = []
    candidates_by_id: dict[str, list[str]] = {}
    for source_id in duplicate_ids:
        candidates = []
        for entity in semantic_entities:
            ids = {str(v).strip() for v in entity.get("source_entity_ids", []) or []}
            if source_id in ids:
                candidates.append({
                    "name": str(entity.get("name", "")).strip(),
                    "class_id": str(entity.get("class_id", "")).strip(),
                    "definition": str(entity.get("definition", "")).strip(),
                })
        candidate_names = [c["name"] for c in candidates]
        if len(candidates) < 2 or len(set(candidate_names)) != len(candidate_names):
            raise RuntimeError(
                f"Cannot safely repair duplicate entity source assignment {source_id}: "
                "candidate canonical names are missing or non-unique."
            )
        candidates_by_id[source_id] = candidate_names
        conflicts.append({
            "source_entity_id": source_id,
            "source_entity": input_by_id.get(source_id, {}),
            "candidate_canonical_entities": candidates,
        })

    prompt = _build_entity_conflict_repair_prompt(conflicts=conflicts)
    repair_run = _call_refinement_part(
        provider=provider, client=client, model=model, system_prompt=system_prompt,
        user_prompt=prompt,
        response_schema=_build_entity_conflict_repair_schema(
            "entity_lineage_conflict_repair"
        ),
        max_output_tokens=max_output_tokens,
        stage_name="Corpus ontology entity lineage conflict repair",
    )
    resolutions = repair_run["payload"].get("resolutions", [])

    selected: dict[str, str] = {}
    for resolution in resolutions:
        source_id = str(resolution.get("source_entity_id", "")).strip()
        canonical_name = str(resolution.get("selected_canonical_name", "")).strip()
        if source_id not in candidates_by_id:
            raise RuntimeError(
                f"Entity conflict repair returned unexpected source ID: {source_id}"
            )
        if source_id in selected:
            raise RuntimeError(
                f"Entity conflict repair returned duplicate resolution for: {source_id}"
            )
        if canonical_name not in candidates_by_id[source_id]:
            raise RuntimeError(
                f"Entity conflict repair selected invalid canonical entity for {source_id}: "
                f"{canonical_name!r}"
            )
        selected[source_id] = canonical_name

    missing = [source_id for source_id in duplicate_ids if source_id not in selected]
    if missing:
        raise RuntimeError(
            "Entity conflict repair omitted source IDs: " + ", ".join(missing)
        )

    repaired_entities: list[dict[str, Any]] = []
    for entity in semantic_entities:
        item = dict(entity)
        canonical_name = str(item.get("name", "")).strip()
        repaired_ids = []
        for value in item.get("source_entity_ids", []) or []:
            source_id = str(value).strip()
            if source_id in selected and selected[source_id] != canonical_name:
                continue
            repaired_ids.append(source_id)
        # A canonical entity with no remaining lineage cannot be rehydrated and is
        # removed deterministically after the conflict decision.
        if repaired_ids:
            item["source_entity_ids"] = repaired_ids
            repaired_entities.append(item)

    # Revalidate the invariant after repair.
    seen: set[str] = set()
    duplicates_after: set[str] = set()
    for entity in repaired_entities:
        for value in entity.get("source_entity_ids", []) or []:
            source_id = str(value).strip()
            if source_id in seen:
                duplicates_after.add(source_id)
            seen.add(source_id)
    if duplicates_after:
        raise RuntimeError(
            "Entity conflict repair failed; duplicate source IDs remain: "
            + ", ".join(sorted(duplicates_after))
        )

    repair_run["conflicts"] = conflicts
    repair_run["resolutions"] = [
        {"source_entity_id": source_id, "selected_canonical_name": selected[source_id]}
        for source_id in duplicate_ids
    ]
    return repaired_entities, repair_run


def _build_triple_refinement_prompt(
    *,
    triples: list[dict[str, Any]],
    canonical_entities: list[str],
    relation: str,
    partition_index: int,
    partition_count: int,
) -> str:
    payload = {
        "relation": relation,
        "partition_index": partition_index,
        "partition_count": partition_count,
        "triple_count": len(triples),
        "triples": triples,
    }
    return f"""
You are performing the RELATIONSHIP phase of semantic refinement of a consolidated ontology.
Entity semantic refinement has already completed. The canonical entity vocabulary below is
FIXED for this phase.

You MAY remove redundant or unsupported relationships. You MUST NOT invent relationships,
change relation types, create entities, rename entities, or use entity names outside the
canonical vocabulary. Subject and object MUST exactly match canonical entity names.

Every returned relationship MUST contain at least one source_triple_id copied exactly from
this partition. If multiple input relationships are semantically redundant and merged,
source_triple_ids MUST contain every contributing source triple ID. Do not infer or synthesize
a relationship by combining separate facts. If no source_triple_id directly supports a
relationship, omit it.

This deterministic partition contains only relation type {relation!r}. Return ONLY relationship
refinement JSON matching the required schema.

CANONICAL ENTITY VOCABULARY
===========================
{json.dumps(canonical_entities, ensure_ascii=False, indent=2)}

RELATIONSHIP PARTITION
======================
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def _call_refinement_part(
    *, provider: str, client: Any, model: str, system_prompt: str,
    user_prompt: str, response_schema: dict[str, Any], max_output_tokens: int,
    stage_name: str,
) -> dict[str, Any]:
    started_at = utcnow()
    perf_started = time.perf_counter()
    valid_json, parsed_payload, raw_text, parse_error = call_model_json(
        provider=provider, client=client, model=model, system_prompt=system_prompt,
        user_prompt=user_prompt, response_schema=response_schema,
        max_output_tokens=max_output_tokens, stage_name=stage_name,
    )
    elapsed = time.perf_counter() - perf_started
    return {
        "payload": parsed_payload, "raw_text": raw_text, "valid_json": valid_json,
        "parse_error": parse_error, "user_prompt": user_prompt,
        "started_at": started_at, "finished_at": utcnow(),
        "elapsed_seconds": round(elapsed, 6),
    }


def _reconcile_curated_triple_provenance(
    discovery_triples: list[dict[str, Any]],
    relationship_runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate lineage against the discovery inventory before rehydration."""
    def spo(triple: dict[str, Any]) -> tuple[Any, Any, Any]:
        return triple.get("subject"), triple.get("relation"), triple.get("object")

    inventory_ids: set[str] = set()
    ids_by_spo: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for triple in discovery_triples:
        source_id = triple["source_triple_id"]
        inventory_ids.add(source_id)
        ids_by_spo[spo(triple)].add(source_id)

    audit: dict[str, Any] = {"corrections": [], "quarantine": []}
    proposals = []
    explicit_claims: Counter[str] = Counter()
    repaired_claims: Counter[str] = Counter()

    for run in relationship_runs:
        for index, triple in enumerate(run["payload"].get("triples", [])):
            entry = {
                "relation_partition": run["relation"],
                "partition_index": run["partition_index"],
                "triple_index": index,
                "original_triple": triple,
            }
            source_ids = triple.get("source_triple_ids")
            if not isinstance(source_ids, list) or not source_ids or any(
                not isinstance(source_id, str) or not source_id.strip()
                for source_id in source_ids
            ):
                audit["quarantine"].append({**entry, "reason": "invalid_source_triple_ids"})
                continue

            unknown_ids = sorted(set(source_ids) - inventory_ids)
            replacements = {}
            if unknown_ids:
                key = spo(triple)
                candidates = []
                if all(isinstance(value, str) for value in key):
                    candidates = sorted(ids_by_spo.get(key, ()))
                if len(candidates) != 1:
                    audit["quarantine"].append({
                        **entry,
                        "reason": "ambiguous_exact_spo" if candidates else "no_exact_spo",
                        "unknown_source_triple_ids": unknown_ids,
                        "candidate_source_triple_ids": candidates,
                    })
                    continue
                replacements = dict.fromkeys(unknown_ids, candidates[0])

            resolved_ids = list(dict.fromkeys(
                replacements.get(source_id, source_id) for source_id in source_ids
            ))
            explicit_ids = set(source_ids) & inventory_ids
            repaired_ids = set(resolved_ids) - explicit_ids
            explicit_claims.update(explicit_ids)
            repaired_claims.update(repaired_ids)
            proposals.append((entry, resolved_ids, replacements, repaired_ids))

    accepted = []
    for entry, resolved_ids, replacements, repaired_ids in proposals:
        # An explicit inventory ID takes precedence over an inferred claim.
        conflicts = [
            source_id for source_id in resolved_ids
            if (
                explicit_claims[source_id] > 1
                or (
                    source_id in repaired_ids
                    and (explicit_claims[source_id] or repaired_claims[source_id] > 1)
                )
            )
        ]
        if conflicts:
            audit["quarantine"].append({
                **entry,
                "reason": "conflicting_source_triple_claims",
                "conflicting_source_triple_ids": conflicts,
                "proposed_replacements": replacements,
            })
            continue

        triple = entry["original_triple"]
        accepted.append({**triple, "source_triple_ids": resolved_ids})
        if triple["source_triple_ids"] != resolved_ids:
            audit["corrections"].append({
                **entry,
                "reason": "unique_exact_spo" if replacements else "duplicate_references",
                "replacements": replacements,
                "resolved_source_triple_ids": resolved_ids,
            })

    return accepted, audit


def _run_partitioned_semantic_refinement(
    *, provider: str, client: Any, model: str, system_prompt: str,
    refinement_input: dict[str, Any], max_output_tokens: int,
    relation_partition_size: int = 250,
    entity_partition_size: int = 100,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Partition and checkpoint entity and relation refinement deterministically."""
    overall_started = utcnow()
    perf_started = time.perf_counter()
    checkpoint_dir = checkpoint_dir or Path(".curation_checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run_cached_call(
        *, checkpoint_path: Path, identity: dict[str, Any], user_prompt: str,
        response_schema: dict[str, Any], stage_name: str,
    ) -> dict[str, Any]:
        fingerprint = sha256_json(identity)
        if checkpoint_path.exists():
            saved = load_json(checkpoint_path)
            if saved.get("fingerprint") != fingerprint:
                raise RuntimeError(
                    f"Curation checkpoint identity mismatch: {checkpoint_path}. "
                    "Preserve the run directory and inspect the curation inputs/configuration."
                )
            run = saved.get("run")
            if not isinstance(run, dict) or not isinstance(run.get("payload"), dict):
                raise RuntimeError(f"Malformed curation checkpoint: {checkpoint_path}")
            run = dict(run)
            for timestamp_key in ("started_at", "finished_at"):
                value = run.get(timestamp_key)
                if isinstance(value, str):
                    run[timestamp_key] = datetime.fromisoformat(value)
            print(f"  curation resume: reusing {checkpoint_path.name}")
            return run
        run = _call_refinement_part(
            provider=provider, client=client, model=model, system_prompt=system_prompt,
            user_prompt=user_prompt, response_schema=response_schema,
            max_output_tokens=max_output_tokens, stage_name=stage_name,
        )
        serializable_run = dict(run)
        for timestamp_key in ("started_at", "finished_at"):
            value = serializable_run.get(timestamp_key)
            if hasattr(value, "isoformat"):
                serializable_run[timestamp_key] = value.isoformat()
        atomic_json(checkpoint_path, {
            "checkpoint_version": 1,
            "fingerprint": fingerprint,
            "identity": identity,
            "run": serializable_run,
        })
        return run

    # Stable sorting makes partition boundaries independent of discovery-result order.
    source_entities = list(refinement_input.get("entities", []))
    source_entities.sort(key=lambda e: (
        normalize_entity_key(e.get("name", "")),
        str(e.get("source_entity_id", "")),
    ))
    if entity_partition_size < 1:
        raise ValueError("entity_partition_size must be at least 1.")
    entity_partitions = [
        source_entities[i:i + entity_partition_size]
        for i in range(0, len(source_entities), entity_partition_size)
    ]
    entity_runs: list[dict[str, Any]] = []
    semantic_entities: list[dict[str, Any]] = []
    removed_entity_source_ids: list[str] = []
    for idx, partition in enumerate(entity_partitions, start=1):
        prompt = _build_partitioned_entity_prompt(
            entities=partition, partition_index=idx, partition_count=len(entity_partitions),
        )
        identity = {
            "kind": "entity_partition",
            "input_hash": sha256_json(partition),
            "prompt_hash": sha256_text(prompt),
            "schema_hash": sha256_json(_build_partitioned_entity_refinement_schema("entity_partition")),
            "provider": provider, "model": model,
            "system_prompt_hash": sha256_text(system_prompt),
            "max_output_tokens": max_output_tokens,
        }
        checkpoint_path = checkpoint_dir / f"entity_partition_{idx:04d}.json"
        run = run_cached_call(
            checkpoint_path=checkpoint_path, identity=identity, user_prompt=prompt,
            response_schema=_build_partitioned_entity_refinement_schema(f"entity_partition_{idx}"),
            stage_name=f"Corpus ontology entity curation [{idx}/{len(entity_partitions)}]",
        )
        entities_out, removed = _validate_entity_partition_coverage(
            payload=run["payload"], input_entities=partition,
            partition_label=f"Entity partition {idx}/{len(entity_partitions)}",
        )
        semantic_entities.extend(entities_out)
        removed_entity_source_ids.extend(removed)
        entity_runs.append({
            "partition_index": idx, "partition_count": len(entity_partitions),
            "input_entity_count": len(partition), "removed_source_entity_ids": removed, **run,
        })

    semantic_entities, entity_reconciliation = _reconcile_partition_entities(semantic_entities)
    # Validate global retained/removed coverage after normalized-name reconciliation.
    expected_entity_ids = {str(e.get("source_entity_id", "")).strip() for e in source_entities}
    retained_entity_ids = [
        str(v).strip()
        for e in semantic_entities
        for v in e.get("source_entity_ids", []) or []
    ]
    all_entity_dispositions = retained_entity_ids + removed_entity_source_ids
    disposition_counts = Counter(all_entity_dispositions)
    duplicates = sorted(v for v, count in disposition_counts.items() if count > 1)
    unknown = sorted(set(all_entity_dispositions) - expected_entity_ids)
    missing = sorted(expected_entity_ids - set(all_entity_dispositions))
    if duplicates or unknown or missing:
        raise RuntimeError(
            "Global entity source-ID coverage validation failed; "
            f"missing={missing[:20]}, unknown={unknown[:20]}, duplicate={duplicates[:20]}"
        )

    source_to_canonical = {
        str(source_id).strip(): str(entity.get("name", "")).strip()
        for entity in semantic_entities
        for source_id in entity.get("source_entity_ids", []) or []
    }
    input_name_to_source_id = {
        str(e.get("name", "")).strip(): str(e.get("source_entity_id", "")).strip()
        for e in source_entities
    }
    name_to_canonical = {
        name: source_to_canonical[source_id]
        for name, source_id in input_name_to_source_id.items()
        if source_id in source_to_canonical and source_to_canonical[source_id]
    }
    canonical_names = sorted({e["name"] for e in semantic_entities}, key=lambda x: (x.casefold(), x))

    rewritten: list[dict[str, Any]] = []
    dropped_missing_endpoint: list[str] = []
    for triple in refinement_input.get("triples", []):
        subject = str(triple.get("subject", "")).strip()
        object_name = str(triple.get("object", "")).strip()
        if subject not in name_to_canonical or object_name not in name_to_canonical:
            dropped_missing_endpoint.append(str(triple.get("source_triple_id", "")).strip())
            continue
        item = dict(triple)
        item["subject"] = name_to_canonical[subject]
        item["object"] = name_to_canonical[object_name]
        rewritten.append(item)

    by_relation: dict[str, list[dict[str, Any]]] = {}
    for triple in rewritten:
        by_relation.setdefault(str(triple.get("relation", "")).strip(), []).append(triple)
    for triples in by_relation.values():
        triples.sort(key=lambda t: (
            str(t.get("subject", "")).casefold(),
            str(t.get("object", "")).casefold(),
            str(t.get("source_triple_id", "")),
        ))

    partition_tasks = []
    for relation in sorted(by_relation):
        triples = by_relation[relation]
        chunks = [triples[i:i + relation_partition_size] for i in range(0, len(triples), relation_partition_size)]
        for idx, chunk in enumerate(chunks, start=1):
            prompt = _build_triple_refinement_prompt(
                triples=chunk, canonical_entities=canonical_names,
                relation=relation, partition_index=idx, partition_count=len(chunks),
            )
            partition_tasks.append((relation, idx, chunk, len(chunks), prompt))

    triple_runs: list[dict[str, Any]] = []
    for relation, idx, chunk, partition_count, prompt in partition_tasks:
        schema = _build_triple_refinement_schema(f"triple_refinement_{idx}")
        identity = {
            "kind": "relationship_partition", "relation": relation,
            "input_hash": sha256_json(chunk), "prompt_hash": sha256_text(prompt),
            "schema_hash": sha256_json(schema), "provider": provider, "model": model,
            "system_prompt_hash": sha256_text(system_prompt),
            "max_output_tokens": max_output_tokens,
        }
        run = run_cached_call(
            checkpoint_path=checkpoint_dir / f"relationship_{normalize_relation_key(relation)}_{idx:04d}.json",
            identity=identity, user_prompt=prompt, response_schema=schema,
            stage_name=f"Corpus ontology relationship curation [{relation} {idx}/{partition_count}]",
        )
        for triple_out in run["payload"].get("triples", []):
            if str(triple_out.get("relation", "")).strip() != relation:
                raise RuntimeError(f"Relationship refinement changed relation type in {relation} partition.")
        triple_runs.append({
            "relation": relation, "partition_index": idx, "partition_count": partition_count,
            "input_triple_count": len(chunk), **run,
        })

    semantic_triples, provenance_audit = _reconcile_curated_triple_provenance(
        # Use the discovery SPOs before the curation entity names are applied.
        refinement_input.get("triples", []), triple_runs,
    )
    elapsed = time.perf_counter() - perf_started
    semantic_refinement = {"entities": semantic_entities, "triples": semantic_triples}
    all_prompts = [r["user_prompt"] for r in entity_runs + triple_runs]
    raw_bundle = {
        "entity_partitions": [
            {"partition_index": r["partition_index"], "raw_response": r["raw_text"]}
            for r in entity_runs
        ],
        "relationship_partitions": [
            {"relation": r["relation"], "partition_index": r["partition_index"], "raw_response": r["raw_text"]}
            for r in triple_runs
        ],
        "removed_entity_source_ids": sorted(removed_entity_source_ids),
        "entity_reconciliation": entity_reconciliation,
    }
    print(f"  Partitioned semantic refinement elapsed: {elapsed:.2f} seconds")
    print(f"  Entity curation partitions: {len(entity_runs)}")
    print(f"  Cross-partition canonical merges: {entity_reconciliation['cross_partition_merge_count']}")
    print(f"  Relationship partitions: {len(triple_runs)}")
    print(f"  Relationship curation: {len(rewritten)} -> {len(semantic_triples)}")
    if dropped_missing_endpoint:
        print(f"  Triples removed after entity curation: {len(dropped_missing_endpoint)}")

    return {
        "semantic_refinement": semantic_refinement,
        "raw_text": json.dumps(raw_bundle, ensure_ascii=False),
        "valid_json": True, "parse_error": None,
        "user_prompt": "\n\n--- PARTITION ---\n\n".join(all_prompts),
        "started_at": overall_started, "finished_at": utcnow(),
        "elapsed_seconds": round(elapsed, 6),
        "provenance_audit": provenance_audit,
        "partition_metadata": {
            "strategy": "deterministic_entity_partitions_then_normalized_reconciliation_then_relation_type",
            "entity_partition_size": entity_partition_size,
            "entity_partition_count": len(entity_runs),
            "removed_entity_source_ids": sorted(removed_entity_source_ids),
            "entity_source_id_coverage": {
                "expected": len(expected_entity_ids),
                "retained": len(retained_entity_ids),
                "removed": len(removed_entity_source_ids),
                "validated": True,
            },
            "entity_reconciliation": entity_reconciliation,
            "checkpoint_dir": str(checkpoint_dir),
            "resumable_provider_calls": True,
            "relation_partition_size": relation_partition_size,
            "relationship_partition_count": len(triple_runs),
            "dropped_missing_endpoint_source_triple_ids": dropped_missing_endpoint,
            "entity_partitions": [
                {"partition_index": r["partition_index"], "partition_count": r["partition_count"],
                 "input_entity_count": r["input_entity_count"], "elapsed_seconds": r["elapsed_seconds"]}
                for r in entity_runs
            ],
            "relationship_partitions": [
                {"relation": r["relation"], "partition_index": r["partition_index"],
                 "partition_count": r["partition_count"], "input_triple_count": r["input_triple_count"],
                 "elapsed_seconds": r["elapsed_seconds"]}
                for r in triple_runs
            ],
        },
    }



def _run_semantic_refinement(
    *,
    provider: str,
    client: Any,
    model: str,
    system_prompt: str,
    refinement_input: dict[str, Any],
    max_output_tokens: int,
) -> dict[str, Any]:
    """
    Run the LLM semantic-refinement stage.

    Returns the parsed semantic refinement together with
    the raw response, validation status, parse error, prompt,
    and execution timestamps.
    """
    user_prompt = build_curation_user_prompt(
        refinement_input=refinement_input
    )

    started_at = utcnow()
    perf_started = time.perf_counter()

    (
        valid_json,
        parsed_payload,
        raw_text,
        parse_error,
    ) = call_model_json(
        provider=provider,
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=(
            build_semantic_refinement_response_schema(
                "semantic_refinement"
            )
        ),
        max_output_tokens=max_output_tokens,
        stage_name="Corpus ontology curation",
    )

    perf_finished = time.perf_counter()
    finished_at = utcnow()

    elapsed_seconds = (
        perf_finished
        - perf_started
    )

    print(
        f"  Semantic refinement elapsed: "
        f"{elapsed_seconds:.2f} seconds"
    )

    return {
        "semantic_refinement": parsed_payload,
        "raw_text": raw_text,
        "valid_json": valid_json,
        "parse_error": parse_error,
        "user_prompt": user_prompt,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": round(
            elapsed_seconds,
            6,
        ),
    }

def _build_curation_metadata(
    *,
    provider: str,
    model: str,
    notes: str,
    curation_prompt_version: str,
    system_prompt: str,
    system_prompt_path: Path,
    discovery_results: list[dict[str, Any]],
    curation_input: dict[str, Any],
    curation_input_path: Path,
    consolidated_ontology: dict[str, Any],
    consolidated_ontology_path: Path,
    consolidation_metadata: dict[str, Any],
    consolidation_metadata_path: Path,
    refinement_input: dict[str, Any],
    refinement_input_path: Path,
    semantic_refinement: dict[str, Any],
    semantic_refinement_output_path: Path,
    refinement_run: dict[str, Any],
    raw_output_path: Path,
    final_ontology: dict[str, Any],
    ontology_output_path: Path,
    rehydration_metadata: dict[str, Any],
    rehydration_metadata_path: Path,
) -> dict[str, Any]:
    """
    Build metadata for the complete curation stage.
    """
    return {
        "provider": provider,
        "model": model,
        "notes": notes,
        "curation_prompt_version": (
            curation_prompt_version
        ),
        "system_prompt_path": str(
            system_prompt_path
        ),
        "system_prompt_hash": sha256_text(
            system_prompt
        ),
        "user_prompt_hash": sha256_text(
            refinement_run["user_prompt"]
        ),
        "started_at_utc": refinement_run[
            "started_at"
        ].isoformat(),
        "finished_at_utc": refinement_run[
            "finished_at"
        ].isoformat(),
        "semantic_refinement_elapsed_seconds": (
            refinement_run[
                "elapsed_seconds"
            ]
        ),
        "valid_json": refinement_run["valid_json"],
        "parse_error": refinement_run["parse_error"],
        "semantic_refinement_execution": refinement_run.get(
            "partition_metadata",
            {"strategy": "single_call"},
        ),

        "curation_input_path": str(
            curation_input_path
        ),
        "curation_input_hash": sha256_json(
            curation_input
        ),

        "consolidated_ontology_path": str(
            consolidated_ontology_path
        ),
        "consolidated_ontology_hash": sha256_json(
            consolidated_ontology
        ),
        "consolidation_metadata_path": str(
            consolidation_metadata_path
        ),
        "consolidation_metadata_hash": sha256_json(
            consolidation_metadata
        ),

        "refinement_input_path": str(
            refinement_input_path
        ),
        "refinement_input_hash": sha256_json(
            refinement_input
        ),

        "raw_output_path": str(
            raw_output_path
        ),

        "semantic_refinement_output_path": str(
            semantic_refinement_output_path
        ),
        "semantic_refinement_output_hash": sha256_json(
            semantic_refinement
        ),

        "rehydration_metadata_path": str(
            rehydration_metadata_path
        ),
        "rehydration_metadata_hash": sha256_json(
            rehydration_metadata
        ),

        "ontology_output_path": str(
            ontology_output_path
        ),
        "ontology_output_hash": sha256_json(
            final_ontology
        ),

        "discovery_ontology_count": len(
            discovery_results
        ),
        "discovery_entity_total": sum(
            len(
                result.get(
                    "ontology",
                    {},
                ).get(
                    "entities",
                    [],
                )
            )
            for result in discovery_results
        ),
        "discovery_triple_total": sum(
            len(
                result.get(
                    "ontology",
                    {},
                ).get(
                    "triples",
                    [],
                )
            )
            for result in discovery_results
        ),

        "consolidated_entity_count": (
            consolidation_metadata.get(
                "consolidated_entity_count",
                0,
            )
        ),
        "consolidated_triple_count": (
            consolidation_metadata.get(
                "consolidated_triple_count",
                0,
            )
        ),
        "removed_duplicate_entity_count": (
            consolidation_metadata[
                "removed_duplicate_entity_count"
            ]
        ),
        "removed_duplicate_or_invalid_triple_count": (
            consolidation_metadata[
                "removed_duplicate_or_invalid_triple_count"
            ]
        ),

        "semantic_entity_count": len(
            semantic_refinement.get(
                "entities",
                [],
            )
        ),
        "semantic_triple_count": len(
            semantic_refinement.get(
                "triples",
                [],
            )
        ),

        "final_entity_count": len(
            final_ontology.get(
                "entities",
                [],
            )
        ),
        "final_triple_count": len(
            final_ontology.get(
                "triples",
                [],
            )
        ),

        "final_entity_evidence_count": (
            rehydration_metadata[
                "final_entity_evidence_count"
            ]
        ),
        "final_triple_evidence_count": (
            rehydration_metadata[
                "final_triple_evidence_count"
            ]
        ),
        "final_supporting_patent_count": (
            rehydration_metadata[
                "final_supporting_patent_count"
            ]
        ),
        "merged_entity_count": (
            rehydration_metadata[
                "merged_entity_count"
            ]
        ),
        "merged_triple_count": (
            rehydration_metadata[
                "merged_triple_count"
            ]
        ),
        "removed_entity_source_count": (
            rehydration_metadata[
                "removed_entity_source_count"
            ]
        ),
        "removed_triple_source_count": (
            rehydration_metadata[
                "removed_triple_source_count"
            ]
        ),
        "removed_invalid_endpoint_triple_count": (
            rehydration_metadata[
                "removed_invalid_endpoint_triple_count"
            ]
        ),
    }

def _print_curation_summary(
    *,
    metadata: dict[str, Any],
    refinement_input: dict[str, Any],
) -> None:
    """
    Print a concise summary of the completed curation stage.
    """
    print()
    print("Completed curation ontology")
    print(
        "  discovery ontologies:  "
        f"{metadata['discovery_ontology_count']}"
    )
    print(
        "  discovery entities:    "
        f"{metadata['discovery_entity_total']}"
    )
    print(
        "  discovery triples:     "
        f"{metadata['discovery_triple_total']}"
    )
    print(
        "  consolidated entities: "
        f"{metadata['consolidated_entity_count']}"
    )
    print(
        "  consolidated triples:  "
        f"{metadata['consolidated_triple_count']}"
    )
    print(
        "  refinement entities:   "
        f"{refinement_input['entity_count']}"
    )
    print(
        "  refinement triples:    "
        f"{refinement_input['triple_count']}"
    )
    print(
        "  semantic entities:     "
        f"{metadata['semantic_entity_count']}"
    )
    print(
        "  semantic triples:      "
        f"{metadata['semantic_triple_count']}"
    )
    print(
        "  final entities:        "
        f"{metadata['final_entity_count']}"
    )
    print(
        "  final triples:         "
        f"{metadata['final_triple_count']}"
    )
    print(
        "  entity evidence:       "
        f"{metadata['final_entity_evidence_count']}"
    )
    print(
        "  triple evidence:       "
        f"{metadata['final_triple_evidence_count']}"
    )
    print(
        "  supporting patents:    "
        f"{metadata['final_supporting_patent_count']}"
    )
    print(
        "  valid JSON:            "
        f"{metadata['valid_json']}"
    )
    print(
        "  invalid endpoint triples removed: "
        f"{metadata[
            'removed_invalid_endpoint_triple_count'
        ]}"
    )

def run_curation_ontology(
    *,
    provider: str,
    client: Any,
    model: str,
    notes: str,
    output_dir: Path,
    discovery_results: list[dict[str, Any]],
    system_prompt: str,
    system_prompt_path: Path,
    curation_prompt_version: str,
    max_output_tokens: int,
    relation_partition_size: int = 250,
    entity_partition_size: int = 100,
) -> dict[str, Any]:
    """
    Create the final corpus ontology from discovery outputs.

    Stages:
    1. Build the discovery curation input.
    2. Consolidate discovery ontologies deterministically.
    3. Build the compact semantic-refinement input.
    4. Run semantic refinement.
    5. Rehydrate deterministic provenance.
    6. Write intermediate and final artifacts.
    7. Record metadata and print a run summary.

    Returns the final ontology, intermediate artifacts,
    artifact paths, and curation metadata.
    """
    curation_dir = output_dir / "final_ontology"
    curation_dir.mkdir(parents=True, exist_ok=True)

    curation_input_path = curation_dir / "curation_input.json"
    raw_output_path = curation_dir / "raw_curation_output.json"
    ontology_output_path = curation_dir / "ontology_output.json"
    metadata_path = curation_dir / "curation_metadata.json"

    consolidated_ontology_path = (
        curation_dir / "deterministic_consolidated_ontology.json"
    )

    consolidation_metadata_path = (
        curation_dir / "deterministic_consolidation_metadata.json"
    )

    refinement_input_path = (
        curation_dir / "deterministic_refinement_input.json"
    )

    (
        curation_input,
        consolidated_ontology,
        consolidation_metadata,
        refinement_input,
    ) = _prepare_curation_inputs(
        discovery_results=discovery_results,
    )

    write_json(
        curation_input_path,
        curation_input
    )

    write_json(
        consolidated_ontology_path,
        consolidated_ontology,
    )

    write_json(
        consolidation_metadata_path,
        consolidation_metadata,
    )

    write_json(
        refinement_input_path,
        refinement_input,
    )

    refinement_run = _run_partitioned_semantic_refinement(
        provider=provider,
        client=client,
        model=model,
        system_prompt=system_prompt,
        refinement_input=refinement_input,
        max_output_tokens=max_output_tokens,
        relation_partition_size=relation_partition_size,
        entity_partition_size=entity_partition_size,
        checkpoint_dir=curation_dir / "curation_checkpoints",
    )

    semantic_refinement = refinement_run[
        "semantic_refinement"
    ]

    semantic_refinement_output_path = (
        curation_dir / "semantic_refinement_output.json"
    )

    rehydration_metadata_path = (
        curation_dir / "rehydration_metadata.json"
    )

    write_json(
        raw_output_path,
        {
            "raw_response": refinement_run["raw_text"],
            "valid_json": refinement_run["valid_json"],
            "parse_error": refinement_run["parse_error"],
        },
    )

    write_json(
        semantic_refinement_output_path,
        semantic_refinement,
    )

    provenance_audit_path = curation_dir / "triple_provenance_audit.json"
    provenance_audit = refinement_run["provenance_audit"]
    write_json(provenance_audit_path, provenance_audit)
    print(
        f"  Triple provenance: {len(provenance_audit['corrections'])} corrected, "
        f"{len(provenance_audit['quarantine'])} quarantined"
    )

    final_ontology, rehydration_metadata = (
        rehydrate_semantic_refinement(
            consolidated_ontology=consolidated_ontology,
            semantic_refinement=semantic_refinement,
        )
    )

    write_json(
        ontology_output_path,
        final_ontology,
    )

    write_json(
        rehydration_metadata_path,
        rehydration_metadata,
    )

    metadata = _build_curation_metadata(
        provider=provider,
        model=model,
        notes=notes,
        curation_prompt_version=(
            curation_prompt_version
        ),
        system_prompt=system_prompt,
        system_prompt_path=system_prompt_path,
        discovery_results=discovery_results,
        curation_input=curation_input,
        curation_input_path=curation_input_path,
        consolidated_ontology=consolidated_ontology,
        consolidated_ontology_path=(
            consolidated_ontology_path
        ),
        consolidation_metadata=(
            consolidation_metadata
        ),
        consolidation_metadata_path=(
            consolidation_metadata_path
        ),
        refinement_input=refinement_input,
        refinement_input_path=refinement_input_path,
        semantic_refinement=semantic_refinement,
        semantic_refinement_output_path=(
            semantic_refinement_output_path
        ),
        refinement_run=refinement_run,
        raw_output_path=raw_output_path,
        final_ontology=final_ontology,
        ontology_output_path=ontology_output_path,
        rehydration_metadata=rehydration_metadata,
        rehydration_metadata_path=(
            rehydration_metadata_path
        ),
    )

    metadata["triple_provenance_audit_path"] = str(provenance_audit_path)
    metadata["triple_provenance_audit_hash"] = sha256_json(provenance_audit)
    metadata["triple_provenance_correction_count"] = len(provenance_audit["corrections"])
    metadata["triple_provenance_quarantine_count"] = len(provenance_audit["quarantine"])
    write_json(metadata_path, metadata)

    _print_curation_summary(
        metadata=metadata,
        refinement_input=refinement_input,
    )

    return {
        # Final ontology
        "ontology": final_ontology,
        "ontology_output_path": str(
            ontology_output_path
        ),

        # Semantic refinement
        "semantic_refinement": semantic_refinement,
        "semantic_refinement_output_path": str(
            semantic_refinement_output_path
        ),

        "triple_provenance_audit_path": str(provenance_audit_path),

        # Provenance rehydration
        "rehydration_metadata": (
            rehydration_metadata
        ),
        "rehydration_metadata_path": str(
            rehydration_metadata_path
        ),

        # Deterministic preparation
        "curation_input_path": str(
            curation_input_path
        ),
        "consolidated_ontology_path": str(
            consolidated_ontology_path
        ),
        "consolidation_metadata_path": str(
            consolidation_metadata_path
        ),
        "refinement_input_path": str(
            refinement_input_path
        ),

        # Complete stage metadata
        "metadata": metadata,
        "metadata_path": str(
            metadata_path
        ),
    }

# =========================================================
# Snapshot experiment artifacts
# =========================================================

def snapshot_experiment(
    *,
    output_dir: Path,
    entity_prompt_path: Path,
    relation_prompt_path: Path,
    curation_prompt_path: Path,
    gold_dir: Path,
) -> None:
    """
    Preserve prompt and ontology artifacts for reproducibility.
    """
    prompt_snapshot_dir = output_dir / "prompt_snapshot"
    ontology_snapshot_dir = output_dir / "ontology_snapshot"

    prompt_snapshot_dir.mkdir(parents=True, exist_ok=True)
    ontology_snapshot_dir.mkdir(parents=True, exist_ok=True)

    copy_if_exists(
        entity_prompt_path,
        prompt_snapshot_dir / entity_prompt_path.name,
    )

    copy_if_exists(
        relation_prompt_path,
        prompt_snapshot_dir / relation_prompt_path.name,
    )

    copy_if_exists(
        curation_prompt_path,
        prompt_snapshot_dir / curation_prompt_path.name,
    )

    copytree_if_exists(
        gold_dir,
        ontology_snapshot_dir / gold_dir.name,
    )


# =========================================================
# Main orchestration
# =========================================================

EXTRACTION_VERSION = "ontology_corpus_induction_v1_15"
OPENAI_REASONING_EFFORT = "medium"


def main() -> None:
    args = parse_args()

    if not args.patent_data_root:
        raise ValueError(
            "Missing patent data root. Provide --patent-data-root or set PATENT_DATA_ROOT."
        )

    prompt_config = resolve_prompt_condition(args.prompt_condition)

    entity_prompt_version = prompt_config["entity_prompt_version"]
    relationship_prompt_version = prompt_config["relationship_prompt_version"]
    curation_prompt_version = prompt_config["curation_prompt_version"]

    hierarchical_consolidation_elapsed_seconds = (0.0)

    document_discovery_summary_path = None
    document_discovery_summary = None

    patent_data_root = Path(args.patent_data_root)
    experiments_root = Path(args.experiments_root)
    gold_dir = Path(args.gold_dir)

    client = build_model_client(
        args.provider,
        local_vllm_base_url=(
            args.local_vllm_base_url
        ),
    )

    document_discovery_results: list[
        dict[str, Any]
    ] = []

    subontology_results: list[
        dict[str, Any]
    ] = []

    corpus_discovery_result: Optional[
        dict[str, Any]
    ] = None

    entity_prompt_path, entity_system_prompt = load_prompt(entity_prompt_version)

    relation_prompt_path, relation_system_prompt = load_prompt(relationship_prompt_version)
    
    curation_prompt_path, curation_system_prompt = load_prompt(curation_prompt_version)

    if args.resume_run_dir is not None:
        output_dir = validate_resume_run_directory(
            args.resume_run_dir
        )

        print(
            "Resume mode:           enabled"
        )

    else:
        run_label = (
            f"corpus_run_{now_label()}_"
            f"{safe_label(args.model)}"
        )

        output_dir = (
            experiments_root
            / args.experiment_name
            / f"seed{args.sample_seed}"
            / run_label
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            "Resume mode:           disabled"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    notifications = ExperimentNotifications(
        output_dir, None if args.dry_run else args.email_to, args.email_progress_hours,
        context={'experiment': args.experiment_name, 'provider': args.provider,
                 'model': args.model, 'prompt_condition': args.prompt_condition,
                 'sample_size': args.sample_size, 'backend': args.execution_backend})
    notifications.emit('started', 'Experiment started')
    try:
        global _BATCH_EXECUTOR
        if args.execution_backend == 'synchronous' and (output_dir / 'provider_batch' / 'manifest.json').exists():
            raise RuntimeError('This run uses provider_batch; resume with --execution-backend provider_batch.')
        if args.execution_backend == 'provider_batch' and not args.dry_run:
            _BATCH_EXECUTOR = BatchExecutor(
                output_dir / 'provider_batch', workers=args.batch_workers,
                max_requests=args.provider_batch_size, max_bytes=args.provider_batch_max_bytes,
                poll_seconds=args.batch_poll_seconds, wait_seconds=args.batch_wait_seconds,
                notifications=notifications,
            )
            # Keep the frozen provider-batch manifest intact while allowing v1.15's
            # curation-only changes. Other resume invariants are validated below.
            prior_batch_config = _BATCH_EXECUTOR.manifest.get("configuration") or {}
            batch_configuration_args = _build_provider_batch_resume_args(args, prior_batch_config)
            _BATCH_EXECUTOR.bind_configuration(
                batch_configuration_args,
                [entity_prompt_path, relation_prompt_path, curation_prompt_path],
                gold_dir,
            )
    
        print("---------------------------------------------")
        print(f"Experiment name:       {args.experiment_name}")
        print(f"Output directory:      {output_dir}")
        print(f"Ontology version:      {ONTOLOGY_VERSION}")
        print(f"Extraction version:    {EXTRACTION_VERSION}")
        print(f"Provider:              {args.provider}")
        print(f"Execution backend:     {args.execution_backend}")
        print(f"Model:                 {args.model}")
        if args.provider == "openai":
            print(f"Reasoning effort:      {args.reasoning_effort}")
        if args.provider == "local_vllm":
            print(
                f"Local vLLM endpoint:   "
                f"{args.local_vllm_base_url}"
            )
            print(
                f"Local deployment:      "
                f"DGX Spark / {args.model} / vLLM"
            )
            print(
                "Local temperature:     0"
            )
            print(
                "Local thinking:        disabled"
            )
        print(f"Notes:                 {args.notes}")
        print(f"Sample size:           {args.sample_size}")
        print(f"Sample seed:           {args.sample_seed}")
        print(f"Batch size:            {args.batch_size}")
        print(f"Discovery mode:        {args.discovery_mode}")
        if args.discovery_mode == "document":
            print(
                f"Sub-ontology size:     "
                f"{args.subontology_size}"
            )
            print(
                "Relationship decomposition: "
                "per_subject"
            )
    
            print(
                "Maximum relationships "
                f"per subject:       "
                f"{args.max_relationships_per_subject}"
            )
        print(f"Claims to use:         {args.claims_to_use}")
        print(f"Chunks to use:         {args.chunks_to_use}")
        print("Discovery protocol:    v4.2_split_discovery")
        print(f"Prompt condition:      {args.prompt_condition}")
        print(f"Entity prompt:         {entity_prompt_version}")
        print(f"Relation prompt:       {relationship_prompt_version}")
        print(f"Curation prompt:       {curation_prompt_version}")
        print("---------------------------------------------")
        print()
    
        snapshot_experiment(
            output_dir=output_dir,
            entity_prompt_path=entity_prompt_path,
            relation_prompt_path=relation_prompt_path,
            curation_prompt_path=curation_prompt_path,
            gold_dir=gold_dir,
        )
    
        corpus_selection_path = (
            output_dir
            / "corpus_selection.json"
        )
    
        if args.resume_run_dir is not None:
            frozen_selection = load_frozen_patent_selection(
                corpus_selection_path
            )
    
            validate_resume_configuration(
                corpus_selection=frozen_selection,
                args=args,
                entity_prompt_version=entity_prompt_version,
                relationship_prompt_version=(
                    relationship_prompt_version
                ),
                curation_prompt_version=(
                    curation_prompt_version
                ),
            )
    
            selected_patents = list(
                frozen_selection["selected_patents"]
            )
    
            patent_batches = [
                list(batch["patent_ids"])
                for batch in frozen_selection["patent_batches"]
            ]
    
            selection_mode = "resume"
    
            print(
                "Using corpus selection from resumed run: "
                f"{corpus_selection_path}"
            )
    
            validate_frozen_patent_selection(
                patent_data_root=patent_data_root,
                selected_patents=selected_patents,
                patent_batches=patent_batches,
            )
    
        elif args.patent_selection_file is not None:
            frozen_selection = load_frozen_patent_selection(
                args.patent_selection_file
            )
    
            selected_patents = list(
                frozen_selection["selected_patents"]
            )
    
            patent_batches = [
                list(batch["patent_ids"])
                for batch in frozen_selection["patent_batches"]
            ]
    
            selection_mode = "frozen"
    
            print(
                f"Using frozen patent selection: "
                f"{args.patent_selection_file}"
            )
    
            validate_frozen_patent_selection(
                patent_data_root=patent_data_root,
                selected_patents=selected_patents,
                patent_batches=patent_batches,
            )
    
        else:
            selected_patents = sample_patents(
                patent_data_root=patent_data_root,
                sample_size=args.sample_size,
                sample_seed=args.sample_seed,
            )
    
            patent_batches = chunk_list(
                selected_patents,
                batch_size=args.batch_size,
            )
    
            selection_mode = "seeded_random"
    
        if _BATCH_EXECUTOR is not None:
            _BATCH_EXECUTOR.bind_corpus(selected_patents, patent_batches, patent_data_root)
    
        print(f"Selected patents: {len(selected_patents)}")
        print(f"Patent batches:   {len(patent_batches)}")
        for idx, batch in enumerate(patent_batches, start=1):
            print(f"  batch_{idx:03d}: {len(batch)} patents")
        print()
    
        if args.resume_run_dir is not None:
            corpus_selection = load_json(
                corpus_selection_path
            )
    
            print(
                "Preserved existing corpus selection: "
                f"{corpus_selection_path}"
            )
    
        else:
            corpus_selection = write_corpus_selection(
                corpus_selection_path,
                experiment_name=args.experiment_name,
                notes=args.notes,
                ontology_version=ONTOLOGY_VERSION,
                prompt_condition=args.prompt_condition,
                entity_prompt_version=entity_prompt_version,
                relationship_prompt_version=relationship_prompt_version,
                curation_prompt_version=curation_prompt_version,
                extraction_version=EXTRACTION_VERSION,
                model=args.model,
                reasoning_effort=(
                    args.reasoning_effort
                    if args.provider == "openai"
                    else None
                ),
                sample_seed=args.sample_seed,
                sample_size=args.sample_size,
                batch_size=args.batch_size,
                claims_to_use=args.claims_to_use,
                chunks_to_use=args.chunks_to_use,
                selected_patents=selected_patents,
                patent_batches=patent_batches,
            )
    
            print(
                f"Wrote corpus selection: "
                f"{corpus_selection_path}"
            )
    
        print()
    
        if args.dry_run:
            print("---------------------------------------------")
            print("DRY RUN SUCCESSFUL")
            print("---------------------------------------------")
            print(f"Selection mode: {selection_mode}")
            print(f"Patents:        {len(selected_patents)}")
            print(
                f"Discovery mode: "
                f"{args.discovery_mode}"
            )
    
            if args.discovery_mode == "batch":
    
                print(
                    f"Batches:        "
                    f"{len(patent_batches)}"
                )
    
                for idx, batch in enumerate(
                    patent_batches,
                    start=1,
                ):
                    print(
                        f"  batch_{idx:03d}: "
                        f"{len(batch)} patents"
                    )
    
            else:
    
                print(
                    f"Documents:      "
                    f"{len(selected_patents)}"
                )
    
                print(
                    f"Sub-ontology size: "
                    f"{args.subontology_size}"
                )
    
                expected_subontologies = (
                    (
                        len(selected_patents)
                        + args.subontology_size
                        - 1
                    )
                    // args.subontology_size
                )
    
                print(
                    f"Expected sub-ontologies: "
                    f"{expected_subontologies}"
                )
    
            print()
            print("Corpus selection was validated.")
            print("No discovery, curation, or other LLM calls were made.")
            return
    
        discovery_stage_perf_started = (
            time.perf_counter()
        )
    
        if args.discovery_mode == "batch":
    
            discovery_results = (
                run_all_discovery_batches(
                    provider=args.provider,
                    client=client,
                    model=args.model,
                    notes=args.notes,
                    output_dir=output_dir,
                    patent_batches=patent_batches,
                    patent_data_root=patent_data_root,
                    claims_to_use=(
                        args.claims_to_use
                    ),
                    chunks_to_use=(
                        args.chunks_to_use
                    ),
    
                    prompt_condition=(
                        args.prompt_condition
                    ),
                    entity_system_prompt=(
                        entity_system_prompt
                    ),
                    entity_system_prompt_path=(
                        entity_prompt_path
                    ),
                    entity_prompt_version=(
                        entity_prompt_version
                    ),
    
                    relation_system_prompt=(
                        relation_system_prompt
                    ),
                    relation_system_prompt_path=(
                        relation_prompt_path
                    ),
                    relation_prompt_version=(
                        relationship_prompt_version
                    ),
    
                    entity_max_output_tokens=(
                        args.max_output_tokens_discovery
                    ),
                    relation_max_output_tokens=(
                        args.max_output_tokens_discovery
                    ),
                )
            )
    
        elif args.discovery_mode == "document":
    
            document_discovery_results = (
                run_all_document_discoveries(
                    provider=args.provider,
                    client=client,
                    model=args.model,
                    notes=args.notes,
                    output_dir=output_dir,
                    selected_patents=(
                        selected_patents
                    ),
                    patent_data_root=(
                        patent_data_root
                    ),
                    claims_to_use=(
                        args.claims_to_use
                    ),
                    chunks_to_use=(
                        args.chunks_to_use
                    ),
    
                    prompt_condition=(
                        args.prompt_condition
                    ),
                    entity_system_prompt=(
                        entity_system_prompt
                    ),
                    entity_system_prompt_path=(
                        entity_prompt_path
                    ),
                    entity_prompt_version=(
                        entity_prompt_version
                    ),
    
                    relation_system_prompt=(
                        relation_system_prompt
                    ),
                    relation_system_prompt_path=(
                        relation_prompt_path
                    ),
                    relation_prompt_version=(
                        relationship_prompt_version
                    ),
    
                    entity_max_output_tokens=(
                        args.max_output_tokens_discovery
                    ),
                    relation_max_output_tokens=(
                        args.max_output_tokens_discovery
                    ),
                    relationship_subject_batch_size=(
                        args.relationship_subject_batch_size
                    ),
                    max_relationships_per_subject=(
                        args.max_relationships_per_subject
                    )
                )
            )
    
            (
                document_discovery_summary_path,
                document_discovery_summary,
            ) = write_discovery_stage_summary(
                output_dir=output_dir,
                discovery_results=(
                    document_discovery_results
                ),
                filename=(
                    "document_discovery_stage_summary.json"
                ),
            )
    
            hierarchical_consolidation_perf_started = (
                time.perf_counter()
            )
    
            subontology_results = (
                build_document_subontologies(
                    document_results=(
                        document_discovery_results
                    ),
                    output_dir=output_dir,
                    subontology_size=(
                        args.subontology_size
                    ),
                )
            )
    
            corpus_discovery_result = (
                build_corpus_ontology_from_subontologies(
                    subontology_results=(
                        subontology_results
                    ),
                    output_dir=output_dir,
                )
            )
    
            discovery_results = [
                corpus_discovery_result
            ]
    
            hierarchical_consolidation_elapsed_seconds = (
                time.perf_counter()
                - hierarchical_consolidation_perf_started
            )
    
            print(
                f"Hierarchical consolidation elapsed: "
                f"{hierarchical_consolidation_elapsed_seconds:.2f} "
                "seconds"
            )
            print()
    
        else:
            raise ValueError(
                "Unsupported discovery mode: "
                f"{args.discovery_mode}"
            )
    
        discovery_stage_elapsed_seconds = (
            time.perf_counter()
            - discovery_stage_perf_started
        )
    
        print(
            f"Discovery stage elapsed: "
            f"{discovery_stage_elapsed_seconds:.2f} "
            "seconds"
        )
        print()
    
        discovery_stage_summary_path, discovery_stage_summary = write_discovery_stage_summary(
            output_dir=output_dir,
           discovery_results=discovery_results,
        )
    
        curation_stage_perf_started = (
            time.perf_counter()
        )
    
        curation_result = run_curation_ontology(
            provider=args.provider,
            client=client,
            model=args.model,
            notes=args.notes,
            output_dir=output_dir,
            discovery_results=discovery_results,
            system_prompt=curation_system_prompt,
            system_prompt_path=curation_prompt_path,
            curation_prompt_version=curation_prompt_version,
            max_output_tokens=args.max_output_tokens_curation,
            relation_partition_size=args.curation_relation_partition_size,
            entity_partition_size=args.curation_entity_partition_size,
        )
    
        curation_stage_elapsed_seconds = (
            time.perf_counter()
            - curation_stage_perf_started
        )
    
        print(
            f"Curation stage elapsed: "
            f"{curation_stage_elapsed_seconds:.2f} "
            "seconds"
        )
        print()
    
        pipeline_elapsed_seconds = (
            discovery_stage_elapsed_seconds
            + curation_stage_elapsed_seconds
        )
    
        curation_effect_summary_path, curation_effect_summary = (
            write_curation_effect_summary(
                output_dir=output_dir,
                discovery_results=discovery_results,
                discovery_stage_summary=discovery_stage_summary,
                curated_ontology=curation_result["ontology"],
            )
        )
    
        curation_effect_metrics = (
            curation_effect_summary["summary"]
        )
    
        if selection_mode == "frozen":
            patent_selection_metadata = {
                "patent_selection": {
                    "mode": selection_mode,
                    "source_file": str(args.patent_selection_file),
                    "sha256": sha256_file(args.patent_selection_file),
                    "patent_count": len(selected_patents),
                    "batch_count": len(patent_batches),
                }       
            }
        else:
            patent_selection_metadata = {
                "patent_selection": {
                    "mode": selection_mode,
                    "seed": args.sample_seed,
                    "sample_size": args.sample_size,
                    "batch_size": args.batch_size,
                    "patent_count": len(selected_patents),
                    "batch_count": len(patent_batches),
                }
            }
    
        run_summary = {
            "experiment_name": args.experiment_name,
            "notes": args.notes,
            "ontology_version": ONTOLOGY_VERSION,
            "extraction_version": EXTRACTION_VERSION,
            "provider": args.provider,
            "model": args.model,
            "reasoning_effort": (
                args.reasoning_effort
                if args.provider == "openai"
                else None
            ),
            "local_vllm_base_url": (
                args.local_vllm_base_url
                if args.provider == "local_vllm"
                else None
            ),
    
            "deployment_type": (
                "local"
                if args.provider == "local_vllm"
                else "hosted"
            ),
    
            "local_runtime": (
                "vllm"
                if args.provider == "local_vllm"
                else None
            ),
    
            "local_hardware": (
                "NVIDIA DGX Spark"
                if args.provider == "local_vllm"
                else None
            ),
    
            "local_model_temperature": (
                0
                if args.provider == "local_vllm"
                else None
            ),
    
            "local_model_thinking_enabled": (
                False
                if args.provider == "local_vllm"
                else None
            ),
    
            "local_context_limit": (
                131072
                if args.provider == "local_vllm"
                else None
            ),
            "max_output_tokens_discovery": (
                args.max_output_tokens_discovery
            ),
            "max_output_tokens_curation": (
                args.max_output_tokens_curation
            ),
            "discovery_stage_elapsed_seconds": round(
                discovery_stage_elapsed_seconds,
                6,
            ),
    
            "curation_stage_elapsed_seconds": round(
                curation_stage_elapsed_seconds,
                6,
            ),
    
            "pipeline_elapsed_seconds": round(
                pipeline_elapsed_seconds,
                6,
            ),
            "patent_selection": patent_selection_metadata["patent_selection"],
            "sample_seed": args.sample_seed,
            "sample_size": args.sample_size,
            "batch_size": args.batch_size,
            "discovery_mode": (
                args.discovery_mode
            ),
    
            "document_level_discovery": (
                args.discovery_mode
                == "document"
            ),
    
            "hierarchical_consolidation": (
                args.discovery_mode
                == "document"
            ),
    
            "subontology_size": (
                args.subontology_size
                if args.discovery_mode
                == "document"
                else None
            ),
    
            "relationship_subject_batch_size":
            (
                args.relationship_subject_batch_size
                if args.discovery_mode == "document"
                else None
            ),
    
            "partitioned_relationship_discovery":
            (
                args.discovery_mode == "document"
            ),
    
            "document_discovery_count": (
                len(document_discovery_results)
                if args.discovery_mode
                == "document"
                else None
            ),
    
            "subontology_count": (
                len(subontology_results)
                if args.discovery_mode
                == "document"
                else None
            ),
    
            "document_discovery_stage_summary_path": (
                str(
                    document_discovery_summary_path
                )
                if document_discovery_summary_path
                else None
            ),
    
            "document_discovery_stage_summary_hash": (
                sha256_json(
                    document_discovery_summary
                )
                if document_discovery_summary
                else None
            ),
    
            "hierarchical_consolidation_elapsed_seconds": (
                round(
                    hierarchical_consolidation_elapsed_seconds,
                    6,
                )
                if args.discovery_mode
                == "document"
                else None
            ),
            "effective_discovery_documents_per_llm_call": (
                1
                if args.discovery_mode
                == "document"
                else args.batch_size
            ),
            "claims_to_use": args.claims_to_use,
            "chunks_to_use": args.chunks_to_use,
            "discovery_protocol_version": "v4.2_split_discovery",
            "prompt_condition": args.prompt_condition,
            "entity_prompt_version": entity_prompt_version,
            "entity_prompt_path": str(entity_prompt_path),
            "entity_prompt_hash": sha256_text(entity_system_prompt),
            "relation_prompt_version": relationship_prompt_version,
            "relation_prompt_path": str(relation_prompt_path),
            "relation_prompt_hash": sha256_text(relation_system_prompt),
            "curation_prompt_version": curation_prompt_version,
            "curation_prompt_path": str(curation_prompt_path),
            "curation_prompt_hash": sha256_text(curation_system_prompt),
            "corpus_selection_path": str(corpus_selection_path),
            "corpus_selection_hash": sha256_json(corpus_selection),
            "discovery_batch_count": (
                len(document_discovery_results)
                if args.discovery_mode
                == "document"
                else len(discovery_results)
            ),
            "curation_input_ontology_count": (
                len(discovery_results)
            ),
            "discovery_entity_total": (
                sum(
                    len(
                        r.get(
                            "ontology",
                            {},
                        ).get(
                            "entities",
                            [],
                        )
                    )
                    for r in (
                        document_discovery_results
                        if args.discovery_mode
                        == "document"
                        else discovery_results
                    )
                )
            ),
            "discovery_triple_total": (
                sum(
                    len(
                        r.get(
                            "ontology",
                            {},
                        ).get(
                            "triples",
                            [],
                        )
                    )
                    for r in (
                        document_discovery_results
                        if args.discovery_mode
                        == "document"
                        else discovery_results
                    )
                )
            ),
            "consolidated_discovery_entity_count": (
                len(
                    corpus_discovery_result
                    .get(
                        "ontology",
                        {},
                    )
                    .get(
                        "entities",
                        [],
                    )
                )
                if corpus_discovery_result
                else None
            ),
    
            "consolidated_discovery_triple_count": (
                len(
                    corpus_discovery_result
                    .get(
                        "ontology",
                        {},
                    )
                    .get(
                        "triples",
                        [],
                    )
                )
                if corpus_discovery_result
                else None
            ),
            "discovery_stage_summary_path": str(discovery_stage_summary_path),
            "discovery_stage_summary_hash": sha256_json(discovery_stage_summary),
            "curation_effect_summary_path": str(curation_effect_summary_path),
            "curation_effect_summary_hash": sha256_json(curation_effect_summary),
    
            "entity_retention_ratio_from_raw": (
                curation_effect_metrics["entity_retention_ratio_from_raw"]
            ),
            "entity_retention_ratio_from_unique": (
                curation_effect_metrics["entity_retention_ratio_from_unique"]
            ),
            "triple_retention_ratio_from_raw": (
                curation_effect_metrics["triple_retention_ratio_from_raw"]
            ),
            "triple_retention_ratio_from_unique": (
                curation_effect_metrics["triple_retention_ratio_from_unique"]
            ),
    
            "retained_exact_entity_count": (
                curation_effect_metrics["retained_exact_count"]
            ),
            "likely_curated_entity_count": (
                curation_effect_metrics["likely_merged_count"]
            ),
            "removed_entity_count": (
                curation_effect_metrics["removed_count"]
            ),
            "added_by_curation_entity_count": (
                curation_effect_metrics["added_by_curation_count"]
            ),
    
            "final_unique_relation_count": (
                curation_effect_metrics["final_unique_relation_count"]
            ),
            "discovery_unique_entity_count": discovery_stage_summary["unique_entity_count"],
            "discovery_entities_in_multiple_batches": (
                discovery_stage_summary["entities_in_multiple_batches"]
            ),
            "discovery_entities_in_all_batches": (
                discovery_stage_summary["entities_in_all_batches"]
            ),
            "discovery_entity_duplicate_rate": (
                discovery_stage_summary["entity_duplicate_rate"]
            ),
            "discovery_unique_triple_count": (
                discovery_stage_summary["unique_triple_count"]
            ),
            "discovery_triples_in_multiple_batches": (
                discovery_stage_summary["triples_in_multiple_batches"]
            ),
            "discovery_triple_duplicate_rate": (
                discovery_stage_summary["triple_duplicate_rate"]
            ),
            "discovery_unique_relation_count": (
                discovery_stage_summary["unique_relation_count"]
            ),
            #"final_ontology_path": curation_result["ontology_output_path"],
            #"final_entity_count": len(
            #    curation_result.get("ontology", {}).get("entities", [])
            #),
            #"final_triple_count": len(
            #    curation_result.get("ontology", {}).get("triples", [])
            #),
            "final_ontology_path": (
                curation_result["ontology_output_path"]
            ),
            "final_entity_count": len(
                curation_result
                .get("ontology", {})
                .get("entities", [])
            ),
            "final_triple_count": len(
                curation_result
                .get("ontology", {})
                .get("triples", [])
            ),
    
            "semantic_refinement_output_path": (
                curation_result["semantic_refinement_output_path"]
            ),
            "rehydration_metadata_path": (
                curation_result["rehydration_metadata_path"]
            ),        
    
            "valid_curation_json": curation_result.get("metadata", {}).get("valid_json", False),
            "parse_error": curation_result.get("metadata", {}).get("parse_error"),
            "created_at_utc": utcnow().isoformat(),
        }
    
        run_summary_path = output_dir / "run_summary.json"
        write_json(run_summary_path, run_summary)
        notifications.emit('completed', 'Experiment completed', run_summary)
    
        print()
        print(f"{args.experiment_name} complete")
        print("-------------------------------------")
        print(f"Run summary:          {run_summary_path}")
        print(f"Final ontology:       {curation_result['ontology_output_path']}")
        print(f"Final entities:       {run_summary['final_entity_count']}")
        print(f"Final triples:        {run_summary['final_triple_count']}")
        print(
            f"Discovery runtime:    "
            f"{discovery_stage_elapsed_seconds:.2f}s"
        )
    
        print(
            f"Curation runtime:     "
            f"{curation_stage_elapsed_seconds:.2f}s"
        )
    
        print(
            f"Pipeline runtime:     "
            f"{pipeline_elapsed_seconds:.2f}s"
        )
        if args.discovery_mode == "document":
            print(
                f"Document discoveries:  "
                f"{len(document_discovery_results)}"
            )
            print(
                f"Sub-ontologies:         "
                f"{len(subontology_results)}"
            )
            print(
                f"Hierarchical merge:     "
                f"{hierarchical_consolidation_elapsed_seconds:.2f}s"
            )
        print(f"Semantic refinement:  {curation_result['semantic_refinement_output_path']}")
        print(f"Rehydration metadata: {curation_result['rehydration_metadata_path']}")
    
        print()
        print("Next scoring command:")
        print(
            "python "
            "/home/kevin/repos/praxis/python/score_ontology_output_v3.py "
            f"--gold-dir {gold_dir} "
            f"--llm-output {curation_result['ontology_output_path']} "
            f"--out-dir {output_dir / 'scoring'} "
            f"--ontology-version {ONTOLOGY_VERSION} "
        )
    except BaseException as exc:
        notifications.failure('Experiment', f'{type(exc).__name__}:{exc}', exc)
        raise
    finally:
        if _BATCH_EXECUTOR is not None:
            _BATCH_EXECUTOR.close()
        notifications.close()


if __name__ == "__main__":
    try:
        main()

    except GoogleDailyQuotaExhaustedError as exc:
        print()
        print("=" * 72)
        print("GEMINI DAILY QUOTA EXHAUSTED")
        print("=" * 72)
        print()
        print(str(exc))

        print(
            "Provider retry delay: "
            f"{format_retry_delay(exc.retry_delay_seconds)}"
        )

        print()
        print(
            "Completed work has been preserved by the existing "
            "checkpoint/resume mechanism."
        )
        print(
            "Re-run the same command after the Gemini quota "
            "resets to resume the experiment."
        )

        print()
        print(
            "Controlled exit code: "
            f"{GOOGLE_DAILY_QUOTA_EXIT_CODE}"
        )

        sys.exit(
            GOOGLE_DAILY_QUOTA_EXIT_CODE
        )
