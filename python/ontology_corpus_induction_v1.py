#!/usr/bin/env python3
"""
ontology_corpus_induction_v1.py

Experiment 8: Corpus-level ontology induction.

This pipeline:
  1. Samples N patents deterministically.
  2. Splits them into batches.
  3. Builds compact corpus input packets.
  4. Generates one partial ontology per batch.
  5. Merges partial ontologies into one corpus ontology.
  6. Writes ontology_output.json compatible with the existing scorer.

This script does not score directly in v1. Scoring can be run using
score_ontology_output.py against merge/ontology_output.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from collections import Counter, defaultdict

from dotenv import load_dotenv
from openai import OpenAI

from config import PROJECT_ROOT, ONTOLOGY_VERSION, ONTOLOGY_PROMPTS_ROOT


# =========================================================
# Environment
# =========================================================

load_dotenv(PROJECT_ROOT / ".env")


# =========================================================
# Generic helpers
# =========================================================

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def now_label() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return sha256_text(canonical)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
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

# =========================================================
# CLI
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run corpus-level ontology induction over sampled patent JSON files."
    )

    parser.add_argument(
        "--experiment-name",
        default="exp8_corpus_level_ontology_induction",
        help="Experiment name used in output metadata.",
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
        help="Number of patents per partial ontology batch.",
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
        "--max-output-tokens-partial",
        type=int,
        default=5000,
        help="Max output tokens for each partial ontology generation call.",
    )

    parser.add_argument(
        "--max-output-tokens-merge",
        type=int,
        default=7000,
        help="Max output tokens for the merge ontology generation call.",
    )

    parser.add_argument(
        "--partial-prompt-version",
        default="v1_corpus_partial_induction",
        help="Prompt version for partial corpus ontology induction.",
    )

    parser.add_argument(
        "--merge-prompt-version",
        default="v1_corpus_merge",
        help="Prompt version for merging partial ontologies.",
    )

    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help="OpenAI model to use.",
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
        default=os.getenv("GOLD_DIR", "/home/kevin/gx10_share/praxis/gold_standard_v0_4"),
        help="Frozen gold standard directory to snapshot.",
    )

    return parser.parse_args()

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
    partial_prompt_version: str,
    merge_prompt_version: str,
    extraction_version: str,
    model: str,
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
        "ontology_version": ontology_version,
        "partial_prompt_version": partial_prompt_version,
        "merge_prompt_version": merge_prompt_version,
        "extraction_version": extraction_version,
        "model": model,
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

    Expected layout:
      prompts/ontology_extraction/
        v1_corpus_partial_induction_system.txt
        v1_corpus_merge_system.txt
    """
    prompt_file_map = {
        "v1_corpus_partial_induction": (
            ONTOLOGY_PROMPTS_ROOT / "corpus_partial" / "v1_corpus_partial_induction_system.txt"
        ),
        "v1_corpus_merge": (
            ONTOLOGY_PROMPTS_ROOT / "corpus_merge" / "v1_corpus_merge_system.txt"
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


def build_partial_user_prompt(batch_input: dict[str, Any]) -> str:
    """
    User prompt for inducing one partial ontology from a 10-patent batch.
    """
    return f"""
Induce a compact semiconductor defect-engineering ontology from the following patent batch.

The batch contains {batch_input.get("patent_count", 0)} patents.

Use only information supported by the patent text.
Prefer concepts and relationships supported across multiple patents.
Include single-patent concepts only when they are clearly central semiconductor manufacturing,
defect, metrology, materials, equipment, process-control, or inspection concepts.

Return only valid JSON matching the required schema.

Patent batch JSON:
{json.dumps(batch_input, ensure_ascii=False, indent=2)}
""".strip()


def build_merge_user_prompt(partial_ontologies: list[dict[str, Any]]) -> str:
    """
    User prompt for merging partial ontologies into one corpus ontology.
    """
    merge_input = {
        "partial_ontology_count": len(partial_ontologies),
        "partial_ontologies": partial_ontologies,
    }

    return f"""
Merge the following partial ontologies into one consolidated semiconductor defect-engineering ontology.

Your task:
1. Deduplicate synonymous entities.
2. Choose clear canonical entity names.
3. Merge supporting patent lists and evidence.
4. Remove weak, unsupported, overly generic, or duplicate concepts.
5. Preserve useful semiconductor manufacturing, defect, metrology, materials, equipment, process, and inspection concepts.
6. Merge duplicate triples and preserve evidence support.
7. Return one final ontology.

Return only valid JSON matching the required schema.

Partial ontologies JSON:
{json.dumps(merge_input, ensure_ascii=False, indent=2)}
""".strip()


def build_corpus_ontology_response_schema(schema_name: str) -> dict[str, Any]:
    """
    Structured output schema for both partial and merged corpus ontologies.

    The scorer only requires:
      entities[].name
      entities[].class_id
      triples[].subject
      triples[].relation
      triples[].object

    Additional corpus-level evidence fields are included for analysis.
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
                            "name": {"type": "string"},
                            "class_id": {"type": "string"},
                            "definition": {"type": "string"},
                            "supporting_patents": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "evidence_count": {"type": "integer"},
                            "evidence": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "patent_id": {"type": "string"},
                                        "text": {"type": "string"},
                                    },
                                    "required": ["patent_id", "text"],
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
                "triples": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "relation": {"type": "string"},
                            "object": {"type": "string"},
                            "supporting_patents": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "evidence_count": {"type": "integer"},
                            "evidence": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "patent_id": {"type": "string"},
                                        "text": {"type": "string"},
                                    },
                                    "required": ["patent_id", "text"],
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
            "required": ["entities", "triples"],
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

# =========================================================
# Partial ontology generation
# =========================================================

def call_openai_json(
    *,
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, Any],
    max_output_tokens: int,
) -> tuple[bool, Optional[dict[str, Any]], str, Optional[str]]:
    """
    Calls OpenAI Responses API and attempts to parse JSON output.

    Returns:
      valid_json, parsed_payload, raw_text, parse_error
    """
    response = client.responses.create(
        model=model,
        max_output_tokens=max_output_tokens,
        text={"format": response_schema},
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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


def run_partial_ontology_batch(
    *,
    client: OpenAI,
    model: str,
    notes: str,
    batch_id: str,
    batch_input: dict[str, Any],
    output_dir: Path,
    system_prompt: str,
    system_prompt_path: Path,
    partial_prompt_version: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """
    Runs one partial corpus ontology induction call.

    Writes:
      corpus_input/batch_XXX_input.json
      partial_ontologies/batch_XXX_raw_output.json
      partial_ontologies/batch_XXX_partial_ontology.json
      partial_ontologies/batch_XXX_metadata.json
    """
    corpus_input_dir = output_dir / "corpus_input"
    partial_dir = output_dir / "partial_ontologies"

    batch_input_path = corpus_input_dir / f"{batch_id}_input.json"
    raw_output_path = partial_dir / f"{batch_id}_raw_output.json"
    partial_ontology_path = partial_dir / f"{batch_id}_partial_ontology.json"
    metadata_path = partial_dir / f"{batch_id}_metadata.json"

    write_json(batch_input_path, batch_input)

    user_prompt = build_partial_user_prompt(batch_input)

    started_at = utcnow()

    valid_json, parsed_payload, raw_text, parse_error = call_openai_json(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=build_corpus_ontology_response_schema(
            f"{batch_id}_partial_ontology"
        ),
        max_output_tokens=max_output_tokens,
    )

    finished_at = utcnow()

    partial_ontology = normalize_ontology_payload(parsed_payload)

    write_json(raw_output_path, {
        "raw_response": raw_text,
        "valid_json": valid_json,
        "parse_error": parse_error,
    })

    write_json(partial_ontology_path, partial_ontology)

    metadata = {
        "batch_id": batch_id,
        "model": model,
        "notes": notes,
        "partial_prompt_version": partial_prompt_version,
        "system_prompt_path": str(system_prompt_path),
        "system_prompt_hash": sha256_text(system_prompt),
        "user_prompt_hash": sha256_text(user_prompt),
        "input_hash": sha256_json(batch_input),
        "batch_input_path": str(batch_input_path),
        "raw_output_path": str(raw_output_path),
        "partial_ontology_path": str(partial_ontology_path),
        "valid_json": valid_json,
        "parse_error": parse_error,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "patent_count": batch_input.get("patent_count", 0),
        "patent_ids": batch_input.get("patent_ids", []),
        "entity_count": len(partial_ontology.get("entities", [])),
        "triple_count": len(partial_ontology.get("triples", [])),
    }

    write_json(metadata_path, metadata)

    print(f"Completed {batch_id}")
    print(f"  patents:  {metadata['patent_count']}")
    print(f"  entities: {metadata['entity_count']}")
    print(f"  triples:  {metadata['triple_count']}")
    print(f"  valid:    {metadata['valid_json']}")

    return {
        "batch_id": batch_id,
        "batch_input_path": str(batch_input_path),
        "partial_ontology_path": str(partial_ontology_path),
        "metadata_path": str(metadata_path),
        "ontology": partial_ontology,
        "metadata": metadata,
    }


def run_all_partial_batches(
    *,
    client: OpenAI,
    model: str,
    output_dir: Path,
    patent_batches: list[list[str]],
    patent_data_root: Path,
    claims_to_use: int,
    chunks_to_use: int,
    partial_system_prompt: str,
    partial_system_prompt_path: Path,
    partial_prompt_version: str,
    max_output_tokens: int,
    notes: str,
) -> list[dict[str, Any]]:
    """
    Builds batch inputs and runs all partial ontology induction calls.
    """
    partial_results: list[dict[str, Any]] = []

    for idx, patent_ids in enumerate(patent_batches, start=1):
        batch_id = f"batch_{idx:03d}"

        print()
        print(f"Running partial ontology induction for {batch_id}")

        batch_input = build_batch_input(
            batch_id=batch_id,
            patent_ids=patent_ids,
            patent_data_root=patent_data_root,
            claims_to_use=claims_to_use,
            chunks_to_use=chunks_to_use,
        )

        result = run_partial_ontology_batch(
            client=client,
            model=model,
            notes=notes,
            batch_id=batch_id,
            batch_input=batch_input,
            output_dir=output_dir,
            system_prompt=partial_system_prompt,
            system_prompt_path=partial_system_prompt_path,
            partial_prompt_version=partial_prompt_version,
            max_output_tokens=max_output_tokens,
        )

        partial_results.append(result)

    return partial_results

# =========================================================
# Merge ontology generation
# =========================================================

def build_merge_input(
    partial_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a compact merge input from partial ontology results.

    Keeps batch IDs and partial ontology payloads together so evidence
    provenance is not lost during merging.
    """
    partial_ontologies = []

    for result in partial_results:
        partial_ontologies.append({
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
        "partial_ontology_count": len(partial_ontologies),
        "partial_ontologies": partial_ontologies,
    }

# =========================================================
# Merge input diagnostics
# =========================================================

def build_merge_input_summary(
    partial_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Summarize the ontology induction behavior before the merge call.

    The summary describes:
      - total and average entity/triple counts
      - unique normalized entities
      - entity overlap across batches
      - relation frequencies
      - entity support by batch and patent
      - duplicate/canonicalization candidates

    This is a diagnostic artifact only. It does not modify the merge input.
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

    for result in partial_results:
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

    partial_count = len(partial_results)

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
        if partial_count > 0 and len(batches) == partial_count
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
        "partial_ontology_count": partial_count,
        "entity_total": entity_total,
        "unique_entity_count": unique_entity_count,
        "duplicate_entity_occurrences": duplicate_entity_occurrences,
        "entity_duplicate_rate": round(entity_duplicate_rate, 6),
        "entities_in_multiple_batches": entities_in_multiple_batches,
        "entities_in_all_batches": entities_in_all_batches,
        "average_entities_per_batch": round(
            entity_total / partial_count,
            6,
        ) if partial_count else 0.0,
        "triple_total": triple_total,
        "unique_triple_count": unique_triple_count,
        "duplicate_triple_occurrences": duplicate_triple_occurrences,
        "triple_duplicate_rate": round(triple_duplicate_rate, 6),
        "triples_in_multiple_batches": triples_in_multiple_batches,
        "average_triples_per_batch": round(
            triple_total / partial_count,
            6,
        ) if partial_count else 0.0,
        "unique_relation_count": len(relation_counter),
        "batches": batch_rows,
        "top_entities": top_entities,
        "top_relations": top_relations,
        "top_triples": top_triples,
        "duplicate_candidates": duplicate_candidates,
    }

    return summary

def write_merge_input_summary(
    *,
    output_dir: Path,
    partial_results: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    """
    Build and write analysis/merge_input_summary.json.
    """
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summary = build_merge_input_summary(partial_results)
    summary_path = analysis_dir / "merge_input_summary.json"

    write_json(summary_path, summary)

    print()
    print("Merge input summary")
    print("-------------------")
    print(f"  partial ontologies:        {summary['partial_ontology_count']}")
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
# Merge effect diagnostics
# =========================================================

def collect_partial_entity_records(
    partial_results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Collect normalized entity records across all partial ontologies.

    Returns:
      normalized entity name -> summary record
    """
    records: dict[str, dict[str, Any]] = {}

    for result in partial_results:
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
    merged_ontology: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Collect normalized entity records from the final merged ontology.
    """
    records: dict[str, dict[str, Any]] = {}

    for entity in merged_ontology.get("entities", []) or []:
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

def find_likely_merge_target(
    removed_name: str,
    final_names: set[str],
) -> str:
    """
    Find a conservative lexical merge candidate.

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

def build_merge_effect_summary(
    *,
    partial_results: list[dict[str, Any]],
    merge_input_summary: dict[str, Any],
    merged_ontology: dict[str, Any],
) -> dict[str, Any]:
    """
    Describe how the merge stage transformed the partial ontologies.

    Entity outcomes:
      - retained_exact: normalized entity exists before and after merge
      - likely_merged: removed entity has a conservative lexical target
      - removed: no matching final entity or likely merge target
      - added_by_merge: final entity did not exist by normalized name
        in the partial ontologies

    'Likely merged' is diagnostic, not a definitive semantic judgment.
    """
    partial_records = collect_partial_entity_records(partial_results)
    final_records = collect_final_entity_records(merged_ontology)

    partial_names = set(partial_records)
    final_names = set(final_records)

    retained_names = sorted(partial_names & final_names)
    removed_names = sorted(partial_names - final_names)
    added_names = sorted(final_names - partial_names)

    retained_entities: list[dict[str, Any]] = []
    likely_merged_entities: list[dict[str, Any]] = []
    removed_entities: list[dict[str, Any]] = []
    added_entities: list[dict[str, Any]] = []

    for name in retained_names:
        partial = partial_records[name]
        final = final_records[name]

        retained_entities.append({
            "normalized_name": name,
            "partial_variants": sorted(partial["variants"]),
            "final_name": final["name"],
            "partial_occurrence_count": partial["occurrence_count"],
            "partial_batch_support_count": len(
                partial["supporting_batches"]
            ),
            "partial_patent_support_count": len(
                partial["supporting_patents"]
            ),
            "final_patent_support_count": len(
                final["supporting_patents"]
            ),
            "partial_evidence_item_count": len(
                partial["evidence_items"]
            ),
            "final_evidence_item_count": final["evidence_item_count"],
        })

    for name in removed_names:
        partial = partial_records[name]
        target = find_likely_merge_target(name, final_names)

        row = {
            "normalized_name": name,
            "partial_variants": sorted(partial["variants"]),
            "partial_occurrence_count": partial["occurrence_count"],
            "batch_support_count": len(partial["supporting_batches"]),
            "supporting_batches": sorted(
                partial["supporting_batches"]
            ),
            "patent_support_count": len(
                partial["supporting_patents"]
            ),
            "supporting_patents": sorted(
                partial["supporting_patents"]
            ),
            "class_ids": sorted(partial["class_ids"]),
        }

        if target:
            likely_merged_entities.append({
                **row,
                "likely_merge_target": target,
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
                "Canonical name introduced during merge or concept "
                "not present by the same normalized name in partial outputs."
            ),
        })

    final_triples = merged_ontology.get("triples", []) or []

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

    partial_entity_total = int(
        merge_input_summary.get("entity_total", 0)
    )
    partial_unique_entities = int(
        merge_input_summary.get("unique_entity_count", 0)
    )
    partial_triple_total = int(
        merge_input_summary.get("triple_total", 0)
    )
    partial_unique_triples = int(
        merge_input_summary.get("unique_triple_count", 0)
    )

    final_entity_count = len(
        merged_ontology.get("entities", []) or []
    )
    final_unique_entity_count = len(final_records)
    final_triple_count = len(final_triples)
    final_unique_triple_count = len(final_triple_keys)

    return {
        "summary": {
            "partial_entity_total": partial_entity_total,
            "partial_unique_entity_count": partial_unique_entities,
            "final_entity_count": final_entity_count,
            "final_unique_entity_count": final_unique_entity_count,
            "retained_exact_count": len(retained_entities),
            "likely_merged_count": len(likely_merged_entities),
            "removed_count": len(removed_entities),
            "added_by_merge_count": len(added_entities),
            "entity_retention_ratio_from_raw": round(
                final_entity_count / partial_entity_total,
                6,
            ) if partial_entity_total else 0.0,
            "entity_retention_ratio_from_unique": round(
                final_unique_entity_count / partial_unique_entities,
                6,
            ) if partial_unique_entities else 0.0,
            "partial_triple_total": partial_triple_total,
            "partial_unique_triple_count": partial_unique_triples,
            "final_triple_count": final_triple_count,
            "final_unique_triple_count": final_unique_triple_count,
            "triple_retention_ratio_from_raw": round(
                final_triple_count / partial_triple_total,
                6,
            ) if partial_triple_total else 0.0,
            "triple_retention_ratio_from_unique": round(
                final_unique_triple_count / partial_unique_triples,
                6,
            ) if partial_unique_triples else 0.0,
            "partial_unique_relation_count": int(
                merge_input_summary.get(
                    "unique_relation_count",
                    0,
                )
            ),
            "final_unique_relation_count": len(final_relations),
        },
        "retained_entities": retained_entities,
        "likely_merged_entities": likely_merged_entities,
        "removed_entities": removed_entities,
        "added_by_merge_entities": added_entities,
        "notes": [
            "Retained entities use exact normalized-name matching.",
            "Likely merged entities use conservative token-containment matching.",
            "Added-by-merge entities may be valid canonical names introduced by the merger; they are not automatically hallucinations.",
            "Removed entities require manual review to distinguish appropriate pruning from excessive compression.",
        ],
    }

def write_merge_effect_summary(
    *,
    output_dir: Path,
    partial_results: list[dict[str, Any]],
    merge_input_summary: dict[str, Any],
    merged_ontology: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    result = build_merge_effect_summary(
        partial_results=partial_results,
        merge_input_summary=merge_input_summary,
        merged_ontology=merged_ontology,
    )

    path = analysis_dir / "merge_effect_summary.json"
    write_json(path, result)

    summary = result["summary"]

    print()
    print("Merge effect summary")
    print("--------------------")
    print(
        f"  entities:      "
        f"{summary['partial_entity_total']} raw / "
        f"{summary['partial_unique_entity_count']} unique "
        f"-> {summary['final_entity_count']} final"
    )
    print(f"  retained exact: {summary['retained_exact_count']}")
    print(f"  likely merged:  {summary['likely_merged_count']}")
    print(f"  removed:        {summary['removed_count']}")
    print(f"  added by merge: {summary['added_by_merge_count']}")
    print(
        f"  triples:       "
        f"{summary['partial_triple_total']} raw / "
        f"{summary['partial_unique_triple_count']} unique "
        f"-> {summary['final_triple_count']} final"
    )
    print(
        f"  relations:     "
        f"{summary['partial_unique_relation_count']} "
        f"-> {summary['final_unique_relation_count']}"
    )
    print(f"  summary file:  {path}")

    return path, result

def run_merge_ontology(
    *,
    client: OpenAI,
    model: str,
    notes: str,
    output_dir: Path,
    partial_results: list[dict[str, Any]],
    system_prompt: str,
    system_prompt_path: Path,
    merge_prompt_version: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """
    Merge partial ontologies into one consolidated corpus ontology.

    Writes:
      merge/merge_input.json
      merge/raw_merge_output.json
      merge/ontology_output.json
      merge/merge_metadata.json
    """
    merge_dir = output_dir / "final_ontology"
    merge_dir.mkdir(parents=True, exist_ok=True)

    merge_input = build_merge_input(partial_results)
    merge_input_path = merge_dir / "merge_input.json"
    raw_output_path = merge_dir / "raw_merge_output.json"
    ontology_output_path = merge_dir / "ontology_output.json"
    metadata_path = merge_dir / "merge_metadata.json"

    write_json(merge_input_path, merge_input)

    user_prompt = build_merge_user_prompt(
        partial_ontologies=[
            item["ontology"]
            for item in merge_input.get("partial_ontologies", [])
        ]
    )

    started_at = utcnow()

    valid_json, parsed_payload, raw_text, parse_error = call_openai_json(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=build_corpus_ontology_response_schema(
            "merged_corpus_ontology"
        ),
        max_output_tokens=max_output_tokens,
    )

    finished_at = utcnow()

    merged_ontology = normalize_ontology_payload(parsed_payload)

    write_json(raw_output_path, {
        "raw_response": raw_text,
        "valid_json": valid_json,
        "parse_error": parse_error,
    })

    write_json(ontology_output_path, merged_ontology)

    metadata = {
        "model": model,
        "notes": notes,
        "merge_prompt_version": merge_prompt_version,
        "system_prompt_path": str(system_prompt_path),
        "system_prompt_hash": sha256_text(system_prompt),
        "user_prompt_hash": sha256_text(user_prompt),
        "merge_input_hash": sha256_json(merge_input),
        "merge_input_path": str(merge_input_path),
        "raw_output_path": str(raw_output_path),
        "ontology_output_path": str(ontology_output_path),
        "valid_json": valid_json,
        "parse_error": parse_error,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "partial_ontology_count": len(partial_results),
        "partial_entity_total": sum(
            len(r.get("ontology", {}).get("entities", []))
            for r in partial_results
        ),
        "partial_triple_total": sum(
            len(r.get("ontology", {}).get("triples", []))
            for r in partial_results
        ),
        "merged_entity_count": len(merged_ontology.get("entities", [])),
        "merged_triple_count": len(merged_ontology.get("triples", [])),
    }

    write_json(metadata_path, metadata)

    print()
    print("Completed merge ontology")
    print(f"  partial ontologies: {metadata['partial_ontology_count']}")
    print(f"  partial entities:   {metadata['partial_entity_total']}")
    print(f"  partial triples:    {metadata['partial_triple_total']}")
    print(f"  merged entities:    {metadata['merged_entity_count']}")
    print(f"  merged triples:     {metadata['merged_triple_count']}")
    print(f"  valid:              {metadata['valid_json']}")

    return {
        "merge_input_path": str(merge_input_path),
        "ontology_output_path": str(ontology_output_path),
        "metadata_path": str(metadata_path),
        "ontology": merged_ontology,
        "metadata": metadata,
    }

# =========================================================
# Snapshot experiment artifacts
# =========================================================

def snapshot_experiment(
    *,
    output_dir: Path,
    partial_prompt_path: Path,
    merge_prompt_path: Path,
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
        partial_prompt_path,
        prompt_snapshot_dir / partial_prompt_path.name,
    )

    copy_if_exists(
        merge_prompt_path,
        prompt_snapshot_dir / merge_prompt_path.name,
    )

    copytree_if_exists(
        gold_dir,
        ontology_snapshot_dir / gold_dir.name,
    )


# =========================================================
# Main orchestration
# =========================================================

EXTRACTION_VERSION = "ontology_corpus_induction_v1"


def main() -> None:
    args = parse_args()

    if not args.patent_data_root:
        raise ValueError(
            "Missing patent data root. Provide --patent-data-root or set PATENT_DATA_ROOT."
        )

    patent_data_root = Path(args.patent_data_root)
    experiments_root = Path(args.experiments_root)
    gold_dir = Path(args.gold_dir)

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    partial_prompt_path, partial_system_prompt = load_prompt(
        args.partial_prompt_version
    )
    merge_prompt_path, merge_system_prompt = load_prompt(
        args.merge_prompt_version
    )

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

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment 8: Corpus-Level Ontology Induction")
    print("---------------------------------------------")
    print(f"Experiment name:       {args.experiment_name}")
    print(f"Output directory:      {output_dir}")
    print(f"Ontology version:      {ONTOLOGY_VERSION}")
    print(f"Extraction version:    {EXTRACTION_VERSION}")
    print(f"Model:                 {args.model}")
    print(f"Notes:                 {args.notes}")
    print(f"Sample size:           {args.sample_size}")
    print(f"Sample seed:           {args.sample_seed}")
    print(f"Batch size:            {args.batch_size}")
    print(f"Claims to use:         {args.claims_to_use}")
    print(f"Chunks to use:         {args.chunks_to_use}")
    print(f"Partial prompt:        {args.partial_prompt_version}")
    print(f"Merge prompt:          {args.merge_prompt_version}")
    print()

    snapshot_experiment(
        output_dir=output_dir,
        partial_prompt_path=partial_prompt_path,
        merge_prompt_path=merge_prompt_path,
        gold_dir=gold_dir,
    )

    selected_patents = sample_patents(
        patent_data_root=patent_data_root,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
    )

    patent_batches = chunk_list(
        selected_patents,
        batch_size=args.batch_size,
    )

    print(f"Selected patents: {len(selected_patents)}")
    print(f"Patent batches:   {len(patent_batches)}")
    for idx, batch in enumerate(patent_batches, start=1):
        print(f"  batch_{idx:03d}: {len(batch)} patents")
    print()

    corpus_selection_path = output_dir / "corpus_selection.json"

    corpus_selection = write_corpus_selection(
        corpus_selection_path,
        experiment_name=args.experiment_name,
        notes=args.notes,
        ontology_version=ONTOLOGY_VERSION,
        partial_prompt_version=args.partial_prompt_version,
        merge_prompt_version=args.merge_prompt_version,
        extraction_version=EXTRACTION_VERSION,
        model=args.model,
        sample_seed=args.sample_seed,
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        claims_to_use=args.claims_to_use,
        chunks_to_use=args.chunks_to_use,
        selected_patents=selected_patents,
        patent_batches=patent_batches,
    )

    print(f"Wrote corpus selection: {corpus_selection_path}")
    print()

    partial_results = run_all_partial_batches(
        client=client,
        model=args.model,
        notes=args.notes,
        output_dir=output_dir,
        patent_batches=patent_batches,
        patent_data_root=patent_data_root,
        claims_to_use=args.claims_to_use,
        chunks_to_use=args.chunks_to_use,
        partial_system_prompt=partial_system_prompt,
        partial_system_prompt_path=partial_prompt_path,
        partial_prompt_version=args.partial_prompt_version,
        max_output_tokens=args.max_output_tokens_partial,
    )

    merge_input_summary_path, merge_input_summary = write_merge_input_summary(
        output_dir=output_dir,
       partial_results=partial_results,
    )

    merge_result = run_merge_ontology(
        client=client,
        model=args.model,
        notes=args.notes,
        output_dir=output_dir,
        partial_results=partial_results,
        system_prompt=merge_system_prompt,
        system_prompt_path=merge_prompt_path,
        merge_prompt_version=args.merge_prompt_version,
        max_output_tokens=args.max_output_tokens_merge,
    )

    merge_effect_summary_path, merge_effect_summary = (
        write_merge_effect_summary(
            output_dir=output_dir,
            partial_results=partial_results,
            merge_input_summary=merge_input_summary,
            merged_ontology=merge_result["ontology"],
        )
    )

    merge_effect_metrics = merge_effect_summary["summary"]

    run_summary = {
        "experiment_name": args.experiment_name,
        "notes": args.notes,
        "ontology_version": ONTOLOGY_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "model": args.model,
        "sample_seed": args.sample_seed,
        "sample_size": args.sample_size,
        "batch_size": args.batch_size,
        "claims_to_use": args.claims_to_use,
        "chunks_to_use": args.chunks_to_use,
        "partial_prompt_version": args.partial_prompt_version,
        "merge_prompt_version": args.merge_prompt_version,
        "partial_prompt_path": str(partial_prompt_path),
        "merge_prompt_path": str(merge_prompt_path),
        "partial_prompt_hash": sha256_text(partial_system_prompt),
        "merge_prompt_hash": sha256_text(merge_system_prompt),
        "corpus_selection_path": str(corpus_selection_path),
        "corpus_selection_hash": sha256_json(corpus_selection),
        "partial_batch_count": len(partial_results),
        "partial_entity_total": sum(
            len(r.get("ontology", {}).get("entities", []))
            for r in partial_results
        ),
        "partial_triple_total": sum(
            len(r.get("ontology", {}).get("triples", []))
            for r in partial_results
        ),
        "merge_input_summary_path": str(merge_input_summary_path),
        "merge_input_summary_hash": sha256_json(merge_input_summary),
        "merge_effect_summary_path": str(merge_effect_summary_path),
        "merge_effect_summary_hash": sha256_json(merge_effect_summary),

        "entity_retention_ratio_from_raw": (
            merge_effect_metrics["entity_retention_ratio_from_raw"]
        ),
        "entity_retention_ratio_from_unique": (
            merge_effect_metrics["entity_retention_ratio_from_unique"]
        ),
        "triple_retention_ratio_from_raw": (
            merge_effect_metrics["triple_retention_ratio_from_raw"]
        ),
        "triple_retention_ratio_from_unique": (
            merge_effect_metrics["triple_retention_ratio_from_unique"]
        ),

        "retained_exact_entity_count": (
            merge_effect_metrics["retained_exact_count"]
        ),
        "likely_merged_entity_count": (
            merge_effect_metrics["likely_merged_count"]
        ),
        "removed_entity_count": (
            merge_effect_metrics["removed_count"]
        ),
        "added_by_merge_entity_count": (
            merge_effect_metrics["added_by_merge_count"]
        ),

        "final_unique_relation_count": (
            merge_effect_metrics["final_unique_relation_count"]
        ),
        "partial_unique_entity_count": merge_input_summary["unique_entity_count"],
        "partial_entities_in_multiple_batches": (
            merge_input_summary["entities_in_multiple_batches"]
        ),
        "partial_entities_in_all_batches": (
            merge_input_summary["entities_in_all_batches"]
        ),
        "partial_entity_duplicate_rate": (
            merge_input_summary["entity_duplicate_rate"]
        ),
        "partial_unique_triple_count": (
            merge_input_summary["unique_triple_count"]
        ),
        "partial_triples_in_multiple_batches": (
            merge_input_summary["triples_in_multiple_batches"]
        ),
        "partial_triple_duplicate_rate": (
            merge_input_summary["triple_duplicate_rate"]
        ),
        "partial_unique_relation_count": (
            merge_input_summary["unique_relation_count"]
        ),
        "final_ontology_path": merge_result["ontology_output_path"],
        "final_entity_count": len(
            merge_result.get("ontology", {}).get("entities", [])
        ),
        "final_triple_count": len(
            merge_result.get("ontology", {}).get("triples", [])
        ),
        "valid_merge_json": merge_result.get("metadata", {}).get("valid_json", False),
        "parse_error": merge_result.get("metadata", {}).get("parse_error"),
        "created_at_utc": utcnow().isoformat(),
    }

    run_summary_path = output_dir / "run_summary.json"
    write_json(run_summary_path, run_summary)

    print()
    print("Experiment 8 corpus induction complete")
    print("-------------------------------------")
    print(f"Run summary:          {run_summary_path}")
    print(f"Final ontology:       {merge_result['ontology_output_path']}")
    print(f"Final entities:       {run_summary['final_entity_count']}")
    print(f"Final triples:        {run_summary['final_triple_count']}")
    print()
    print("Next scoring command:")
    print(
        "/home/kevin/miniconda3/envs/praxis_env/bin/python "
        "/home/kevin/repos/praxis/python/score_ontology_output.py "
        f"--gold-dir {gold_dir} "
        f"--llm-output {merge_result['ontology_output_path']} "
        f"--out-dir {output_dir / 'scoring'}"
        f"--ontology-version {ONTOLOGY_VERSION} "
    )


if __name__ == "__main__":
    main()