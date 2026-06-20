from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import psycopg
from psycopg import rows
from openai import OpenAI

import random
import hashlib

import argparse

from config import PROJECT_ROOT
load_dotenv(PROJECT_ROOT / ".env")

# =========================================================
# HELPERS
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ontology extraction over sampled patent JSON files."
    )

    parser.add_argument("--sample-size", type=int, default=int(os.getenv("SAMPLE_SIZE", 20)))
    parser.add_argument("--sample-seed", type=int, default=int(os.getenv("SAMPLE_SEED", 42)))
    parser.add_argument("--claims-to-use", type=int, default=int(os.getenv("CLAIMS_TO_USE", 2)))
    parser.add_argument("--chunks-to-use", type=int, default=int(os.getenv("CHUNKS_TO_USE", 2)))
    parser.add_argument("--max-output-tokens", type=int, default=int(os.getenv("MAX_OUTPUT_TOKENS", 1200)))

    return parser.parse_args()

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def check_table_support(schema: dict[str, Any], text_blob: str) -> list[str]:
    unsupported = []
    text_lower = (text_blob or "").lower()

    for table in schema.get("tables", []):
        table_name = str(table.get("table_name", "")).strip().lower()
        if table_name and table_name not in text_lower:
            unsupported.append(table_name)

    return unsupported


def require_patent_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Patent JSON not found: {path}")
    return load_json(path)

def get_random_patents(root: Path, n: int = 5, seed: int = 42) -> list[str]:
    all_patents = sorted([
        p.name for p in root.iterdir()
        if p.is_dir()
    ])

    rng = random.Random(seed)

    if len(all_patents) < n:
        print(f"Warning: only found {len(all_patents)} patents, returning all")
        return all_patents

    return rng.sample(all_patents, n)


# =========================================================
# DB HELPERS
# =========================================================

def get_or_create_experiment(
    conn: psycopg.Connection,
    experiment_name: str,
    description: Optional[str] = None,
    sample_seed: Optional[int] = None,
    sample_size: Optional[int] = None,
) -> int:
    with conn.cursor(row_factory=rows.dict_row) as cur:
        cur.execute(
            """
            INSERT INTO public.experiments (
                experiment_name,
                description,
                sample_seed,
                sample_size
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (experiment_name)
            DO UPDATE SET
                description = COALESCE(public.experiments.description, EXCLUDED.description),
                sample_seed = COALESCE(public.experiments.sample_seed, EXCLUDED.sample_seed),
                sample_size = COALESCE(public.experiments.sample_size, EXCLUDED.sample_size)
            RETURNING experiment_id
            """,
            (experiment_name, description, sample_seed, sample_size),
        )
        row = cur.fetchone()
        if not row:
            raise RuntimeError(f"Could not get/create experiment_id for {experiment_name}")
        return int(row["experiment_id"])


def ensure_experiment_patent(
    conn: psycopg.Connection,
    experiment_id: int,
    patent_id: str,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.experiment_patents (experiment_id, patent_id)
            VALUES (%s, %s)
            ON CONFLICT (experiment_id, patent_id) DO NOTHING
            """,
            (experiment_id, patent_id),
        )


def insert_experiment_run(
    conn: psycopg.Connection,
    *,
    experiment_id: int,
    patent_id: str,
    model_id: str,
    prompt_version: str,
    pipeline_version: str,
    system_prompt: str,
    user_prompt: str,
    system_prompt_hash: str | None = None,
    user_prompt_hash: str | None = None,
    claims_used: int,
    chunks_used: int,
    chunk_size: int,
    chunk_overlap: int,
    input_hash: Optional[str],
    started_at: datetime,
    finished_at: datetime,
    input_snapshot_path: str,
    raw_output_path: str,
    normalized_schema_path: str,
    evaluation_path: str,
    valid_json: bool,
    table_count: int,
    relationship_count: int,
    unsupported_tables: list[str],
    notes: Optional[str] = None,
) -> str:
    run_id = str(uuid.uuid4())

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO public.experiment_runs (
                run_id,
                experiment_id,
                patent_id,
                model_id,
                prompt_version,
                pipeline_version,
                system_prompt,
                user_prompt,
                system_prompt_hash,
                user_prompt_hash,
                claims_used,
                chunks_used,
                chunk_size,
                chunk_overlap,
                input_hash,
                started_at,
                finished_at,
                input_snapshot_path,
                raw_output_path,
                normalized_schema_path,
                evaluation_path,
                valid_json,
                table_count,
                relationship_count,
                unsupported_tables,
                notes
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s::jsonb, %s
            )
            """,
            (
                run_id,
                experiment_id,
                patent_id,
                model_id,
                prompt_version,
                pipeline_version,
                system_prompt,
                user_prompt,
                system_prompt_hash or sha256_text(system_prompt),
                user_prompt_hash or sha256_text(user_prompt),
                claims_used,
                chunks_used,
                chunk_size,
                chunk_overlap,
                input_hash,
                started_at,
                finished_at,
                input_snapshot_path,
                raw_output_path,
                normalized_schema_path,
                evaluation_path,
                valid_json,
                table_count,
                relationship_count,
                json.dumps(unsupported_tables),
                notes,
            ),
        )

    return run_id

# =========================================================
# CONFIG
# =========================================================

MODEL = os.getenv("OPENAI_MODEL")
PROMPT_VERSION = "v3_ontology_extraction"
PIPELINE_VERSION = "v3_ontology_scoring"

ARGS = parse_args()

SAMPLE_SEED = ARGS.sample_seed
SAMPLE_SIZE = ARGS.sample_size
CLAIMS_TO_USE = ARGS.claims_to_use
CHUNKS_TO_USE = ARGS.chunks_to_use
MAX_OUTPUT_TOKENS = ARGS.max_output_tokens

DB_CONN_STR = os.environ["DB_CONN_STR"]

EXPERIMENT_NAME = "exp4_single_doc_ontology_extraction_multiple_patents"
EXPERIMENT_DESCRIPTION = "Single-document ontology extraction from semiconductor patents scored against gold standard."

PATENT_DATA_ROOT = Path(os.environ["PATENT_DATA_ROOT"])
OUTPUT_ROOT = Path(os.environ["EXPERIMENT_OUTPUT_ROOT"])

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

TEST_PATENTS = get_random_patents(PATENT_DATA_ROOT, SAMPLE_SIZE, SAMPLE_SEED)

print("Selected patents:")
for p in TEST_PATENTS:
    print(f"  {p}")

DESCRIPTION_CHUNK_SIZE = 3000
DESCRIPTION_CHUNK_OVERLAP = 250

# =========================================================
# PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are an expert ontology extraction system specializing in semiconductor manufacturing, defect engineering, process control, metrology, and factory automation.

Your task is to extract ontology elements from semiconductor patent text.

Use only information supported by the input text. Do not invent entities, relations, causes, defects, tools, measurements, or process steps.

Return ONLY valid JSON matching the required schema.

Extract:
1. entities: domain concepts explicitly present or strongly implied in the text
2. triples: semantic relationships among extracted entities

Use relation names from this controlled set when possible:
is_a, part_of, occurs_during, uses, produces, removes, caused_by, contributes_to, affects, results_in, mitigated_by, measured_by, has_measurement, has_parameter, has_unit, controls, reports, monitors, triggers, located_in

Prefer canonical semiconductor terms when appropriate:
wafer, equipment, process tool, inspection tool, metrology tool, lithography, etching, deposition, oxidation, implantation, cleaning, CMP, photoresist, silicon, oxide, nitride, layer, pattern, particle defect, pattern defect, surface defect, structural defect, electrical defect, contamination defect, critical dimension, overlay, thickness, roughness, uniformity, yield, temperature, pressure, flow rate, RF power, dose.

Include evidence_text for every entity and triple when possible.
Focus on precision over completeness.
""".strip()

def build_user_prompt(
    patent_id: str,
    title: str,
    abstract: str,
    claims_text: str,
    chunk_text: str,
) -> str:
   return f"""
Extract semiconductor ontology elements from the following patent content.

Return entities and triples only when supported by the text.

Patent ID: {patent_id}

Title:
{title}

Abstract:
{abstract}

Claims:
{claims_text}

Description Chunks:
{chunk_text}
""".strip()


def build_structured_response_schema() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "ontology_extraction_output",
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
                            "evidence_text": {"type": "string"},
                            "source_doc": {"type": "string"}
                        },
                        "required": ["name", "class_id", "evidence_text", "source_doc"],
                        "additionalProperties": False
                    }
                },
                "triples": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "relation": {"type": "string"},
                            "object": {"type": "string"},
                            "evidence_text": {"type": "string"},
                            "source_doc": {"type": "string"}
                        },
                        "required": ["subject", "relation", "object", "evidence_text", "source_doc"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["entities", "triples"],
            "additionalProperties": False
        }
    }


# =========================================================
# CORE RUN FUNCTION
# =========================================================

def run_single_patent(
    conn: psycopg.Connection,
    experiment_id: int,
    patent: dict[str, Any],
    patent_id: str,
    batch_selection: list[str],
    batch_seed: Optional[int],
) -> str:
    """
    Run one patent through the schema-generation experiment pipeline.

    Returns:
        run_id (str): UUID of the inserted experiment run
    """

    title = patent["patent_metadata"].get("title") or ""
    abstract = patent["patent_metadata"].get("abstract") or ""

    claims = patent["content"].get("claims", [])[:CLAIMS_TO_USE]

    sections = patent["content"].get("description", {}).get("sections", [])
    description_chunks: list[dict[str, Any]] = []

    if sections:
        description_chunks = sections[0].get("chunks", [])[:CHUNKS_TO_USE]

    claims_text = "\n\n".join(
        c.get("claim_text", "") for c in claims if c.get("claim_text")
    )

    chunk_text = "\n\n".join(
        c.get("text", "") for c in description_chunks if c.get("text")
    )

    user_prompt = build_user_prompt(
        patent_id=patent_id,
        title=title,
        abstract=abstract,
        claims_text=claims_text,
        chunk_text=chunk_text,
    )

    # Make sure this patent is registered to the experiment
    ensure_experiment_patent(
        conn=conn,
        experiment_id=experiment_id,
        patent_id=patent_id,
    )

    # Unique output directory per patent/run
    run_label = f"{patent_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = OUTPUT_ROOT / run_label
    output_dir.mkdir(parents=True, exist_ok=True)

    input_snapshot_path = output_dir / "input_snapshot.json"
    raw_output_path = output_dir / "raw_output.json"
    normalized_schema_path = output_dir / "normalized_schema.json"
    ontology_output_path = output_dir / "ontology_output.json"
    evaluation_path = output_dir / "evaluation.json"

    input_snapshot = {
        "experiment_name": EXPERIMENT_NAME,
        "prompt_version": PROMPT_VERSION,
        "model": MODEL,
        "patent_id": patent_id,
        "experiment_config": {
            "claims_used": CLAIMS_TO_USE,
            "chunks_used": CHUNKS_TO_USE,
            "chunk_size": DESCRIPTION_CHUNK_SIZE,
            "chunk_overlap": DESCRIPTION_CHUNK_OVERLAP,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        "input_hash": patent.get("document_metadata", {}).get("input_hash"),
        "title": title,
        "abstract": abstract,
        "claims": claims,
        "description_chunks": description_chunks,
    }

    input_snapshot["batch_seed"] = batch_seed
    input_snapshot["batch_size"] = len(batch_selection)
    input_snapshot["batch_selection"] = batch_selection
    input_snapshot["prompt_version"] = PROMPT_VERSION
    input_snapshot["system_prompt"] = SYSTEM_PROMPT
    input_snapshot["user_prompt"] = user_prompt
    input_snapshot["system_prompt_hash"] = sha256_text(SYSTEM_PROMPT)
    input_snapshot["user_prompt_hash"] = sha256_text(user_prompt)
    
    write_json(input_snapshot_path, input_snapshot)

    started_at = utcnow()

    response = client.responses.create(
        model=MODEL,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        text={"format": build_structured_response_schema()},
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    finished_at = utcnow()

    raw_text = response.output_text

    write_json(raw_output_path, {
        "raw_response": raw_text
    })

    valid_json = True
    parse_error = None
    schema = None

    try:
        schema = json.loads(raw_text)
    except Exception as e:
        valid_json = False
        parse_error = str(e)

    normalized_payload = {
        "patent_id": patent_id,
        "valid_json": valid_json,
        "parse_error": parse_error,
        "schema": schema,
    }
    write_json(normalized_schema_path, normalized_payload)

    if schema:
        ontology_output = {
            "entities": schema.get("entities", []),
            "triples": schema.get("triples", []),
        }
    else:
        ontology_output = {
            "entities": [],
            "triples": [],
        }

    write_json(ontology_output_path, ontology_output)

    full_text = f"{abstract}\n\n{claims_text}\n\n{chunk_text}".strip()
    unsupported_tables = []

    evaluation = {
        "valid_json": valid_json,
        "parse_error": parse_error,
        "entity_count": len(schema.get("entities", [])) if schema else 0,
        "triple_count": len(schema.get("triples", [])) if schema else 0,
        "ontology_output_path": str(ontology_output_path),
        "unsupported_tables": unsupported_tables,
    }
    write_json(evaluation_path, evaluation)

    run_id = insert_experiment_run(
        conn=conn,
        experiment_id=experiment_id,
        patent_id=patent_id,
        model_id=MODEL,
        prompt_version=PROMPT_VERSION,
        pipeline_version=PIPELINE_VERSION,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        system_prompt_hash=sha256_text(SYSTEM_PROMPT),
        user_prompt_hash=sha256_text(user_prompt),
        claims_used=CLAIMS_TO_USE,
        chunks_used=CHUNKS_TO_USE,
        chunk_size=DESCRIPTION_CHUNK_SIZE,
        chunk_overlap=DESCRIPTION_CHUNK_OVERLAP,
        input_hash=patent.get("document_metadata", {}).get("input_hash"),
        started_at=started_at,
        finished_at=finished_at,
        input_snapshot_path=str(input_snapshot_path),
        raw_output_path=str(raw_output_path),
        normalized_schema_path=str(normalized_schema_path),
        evaluation_path=str(evaluation_path),
        valid_json=evaluation["valid_json"],
        table_count=evaluation["entity_count"],
        relationship_count=evaluation["triple_count"],
        unsupported_tables=evaluation["unsupported_tables"],
        notes=f"single patent run for {patent_id}",
    )

    print(f"Completed patent {patent_id}")
    print(f"  run_id: {run_id}")
    print(f"  entities: {evaluation['entity_count']}")
    print(f"  triples: {evaluation['triple_count']}")
    print(f"  ontology_output_path: {evaluation['ontology_output_path']}")
    print(f"  unsupported_tables: {evaluation['unsupported_tables']}")

    return {
        "run_id": run_id,
        "patent_id": patent_id,
        "output_dir": str(output_dir),
        "ontology_output_path": str(ontology_output_path),
    }

# =========================================================
# MAIN RUN
# =========================================================

def main() -> None:
    with psycopg.connect(DB_CONN_STR) as conn:
        experiment_id = get_or_create_experiment(
            conn,
            experiment_name=EXPERIMENT_NAME,
            description=EXPERIMENT_DESCRIPTION,
            sample_seed=SAMPLE_SEED,
            sample_size=SAMPLE_SIZE,
        )
        conn.commit()

        for patent_id in TEST_PATENTS:
            try:
                input_path = PATENT_DATA_ROOT / patent_id / "source.json"

                if not input_path.exists():
                    print(f"Skipping missing file: {input_path}")
                    continue

                patent = load_json(input_path)

                run_single_patent(
                    conn=conn,
                    experiment_id=experiment_id,
                    patent=patent,
                    patent_id=patent_id,
                    batch_selection=TEST_PATENTS,
                    batch_seed=SAMPLE_SEED,
                )

                conn.commit()

            except Exception as e:
                conn.rollback()
                print(f"Error for {patent_id}: {e}")
                continue

if __name__ == "__main__":
    main()
