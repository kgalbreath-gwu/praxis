from __future__ import annotations

import csv
import json
import hashlib
from pathlib import Path
from typing import Any, Optional

import psycopg
from psycopg import rows


# =========================================================
# CONFIG
# =========================================================

DB_CONN_STR = "postgresql://postgres:***REMOVED***@192.168.5.133:5432/praxis"

DESCRIPTION_JSON_PATH = Path("/home/kevin/gx10_share/patent_detail/matched/g_detail_desc_text_2020_2025_matches_full.json")

# Patents used as direct gold-standard evidence must not enter the experimental corpus.
EXCLUSION_LIST_PATH = Path("/home/kevin/repos/praxis/gold_standard/gold_standard_v1_0/experimental_corpus_exclusions.csv")

# Where to write the new enriched JSON files
# Where to write the new enriched JSON files
OUTPUT_ROOT = Path("/home/kevin/gx10_share/praxis/data/patents")

# Optional filters
ONLY_US = True
GRANT_YEAR_START = 2020
GRANT_YEAR_END = 2025
MIN_RELEVANCE_SCORE = 50  # or None to disable relevance filtering
LIMIT = None  # export all qualifying patents after exclusions

# Chunking settings
DESCRIPTION_CHUNK_SIZE = 3000
DESCRIPTION_CHUNK_OVERLAP = 250


# =========================================================
# HELPERS
# =========================================================

def canonical_json_hash(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def parse_pg_text_array_2d(value: Any) -> list[str]:
    """
    patents.cpc_codes is text[][]
    Flatten examples like:
      [["H01L21/66"], ["G06T7/00"]] -> ["H01L21/66", "G06T7/00"]
    """
    if value is None:
        return []

    flattened: list[str] = []

    if isinstance(value, list):
        for item in value:
            if isinstance(item, list):
                for sub in item:
                    sub = normalize_text(sub)
                    if sub:
                        flattened.append(sub)
            else:
                item = normalize_text(item)
                if item:
                    flattened.append(item)

    return flattened


def split_semicolon_text(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(";") if part.strip()]


def safe_iso_date(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_exclusion_ids(csv_path: Path) -> set[str]:
    """
    Load patent IDs that must be excluded from the experimental corpus.

    The loader accepts common identifier column names so the frozen exclusion
    artifact can remain the source of truth without hard-coding patent IDs here.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Exclusion list not found: {csv_path}")

    exclusion_ids: set[str] = set()
    candidate_columns = (
        "patent_id",
        "document_id",
        "source_id",
        "patent",
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Exclusion list has no header row: {csv_path}")

        id_column = next(
            (col for col in candidate_columns if col in reader.fieldnames),
            None,
        )
        if id_column is None:
            raise ValueError(
                "Could not identify a patent ID column in exclusion list. "
                f"Found columns: {reader.fieldnames}"
            )

        for row in reader:
            patent_id = normalize_text(row.get(id_column))
            if patent_id:
                exclusion_ids.add(patent_id)

    print(f"Loaded excluded patent IDs: {len(exclusion_ids):,}")
    return exclusion_ids


def chunk_text(
    text: Optional[str],
    chunk_size: int = 3000,
    overlap: int = 250,
    prefix: str = "detailed_description",
) -> list[dict[str, Any]]:
    """
    Simple overlapping character-based chunker.
    """
    if not text:
        return []

    text = text.strip()
    if not text:
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_order = 1
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_value = text[start:end]

        chunks.append(
            {
                "chunk_id": f"{prefix}_{chunk_order:03d}",
                "chunk_order": chunk_order,
                "char_start": start,
                "char_end": end,
                "text": chunk_value,
            }
        )

        if end >= text_len:
            break

        start = end - overlap
        chunk_order += 1

    return chunks


# =========================================================
# DESCRIPTION JSON LOADING
# =========================================================

def load_description_lookup(json_path: Path) -> dict[str, dict[str, Any]]:
    """
    Supports:
      1) JSON array of objects
      2) JSONL / NDJSON
      3) wrapped object with records/items/rows/data/results

    Expected record shape:
      {
        "patent_id": "12195050",
        "description_text": "..."
      }

    Returns:
      {
        "12195050": {
            "patent_id": "12195050",
            "description_text": "..."
        }
      }
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Description JSON file not found: {json_path}")

    text = json_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    records: list[dict[str, Any]] = []

    # Try regular JSON first
    try:
        parsed = json.loads(text)

        if isinstance(parsed, list):
            records = [r for r in parsed if isinstance(r, dict)]

        elif isinstance(parsed, dict):
            for key in ("records", "items", "rows", "data", "results"):
                if isinstance(parsed.get(key), list):
                    records = [r for r in parsed[key] if isinstance(r, dict)]
                    break

            if not records and "patent_id" in parsed:
                records = [parsed]

    except json.JSONDecodeError:
        # Fallback: JSONL / NDJSON
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue

    lookup: dict[str, dict[str, Any]] = {}
    for rec in records:
        patent_id = normalize_text(rec.get("patent_id"))
        if not patent_id:
            continue

        lookup[patent_id] = {
            "patent_id": patent_id,
            "description_text": normalize_text(rec.get("description_text")),
        }

    print(f"Loaded description records: {len(lookup):,}")
    return lookup


# =========================================================
# DB READ
# =========================================================

def fetch_patent_rows(
    conn: psycopg.Connection,
    only_us: bool = False,
    grant_year_start: Optional[int] = None,
    grant_year_end: Optional[int] = None,
    min_relevance_score: Optional[int] = None,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    
    params = []
    conditions = []

    join_clause = ""
    if min_relevance_score is not None:
        join_clause = """
            INNER JOIN public.patent_relevance_scores prs
                ON prs.patent_id = p.patent_id
        """
        conditions.append("prs.total_relevance_score >= %s")
        params.append(min_relevance_score)

    # Add "us_only" if True
    if only_us:
        conditions.append("p.us_only = TRUE")

    # Inclusive grant-year range, implemented as date boundaries.
    if grant_year_start is not None:
        conditions.append("p.grant_date >= %s")
        params.append(f"{grant_year_start}-01-01")

    if grant_year_end is not None:
        conditions.append("p.grant_date < %s")
        params.append(f"{grant_year_end + 1}-01-01")

    # Combine them into a single string
    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)
    else:
        where_clause = ""
    
    #where_clause = "WHERE us_only = TRUE AND EXTRACT(YEAR FROM grant_date) = 2025" if only_us else ""

    limit_clause = f"LIMIT {int(limit)}" if limit else ""

    sql = f"""
    SELECT
        p.patent_id,
        p.input_hash,
        p.source,
        p.source_url,
        p.retrieved_on,
        p.us_only,
        p.title,
        p.abstract,
        p.assignee,
        p.inventors,
        p.filing_date,
        p.publication_date,
        p.grant_date,
        p.application_number,
        p.cpc_codes,
        p.basic_patent_id,
        p.jurisdiction,
        p.process_steps,
        p.defects,
        p.equipment,
        p.metrics,
        p.abstract_length,
        p.short_abstract_length,
        p.claims,
        p.json_path
        {", prs.total_relevance_score" if min_relevance_score is not None else ""}
    FROM public.patents p
    {join_clause}
    {where_clause}
    ORDER BY {"prs.total_relevance_score DESC," if min_relevance_score is not None else ""} p.patent_id
    {limit_clause}
    """

    with conn.cursor(row_factory=rows.dict_row) as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def fetch_claims_for_basic_patent_id(
    conn: psycopg.Connection,
    basic_patent_id: str,
) -> list[dict[str, Any]]:
    """
    Join through public.patents using basic_patent_id.
    DISTINCT helps avoid duplicates if multiple rows share a basic_patent_id.
    """
    sql = """
        SELECT DISTINCT
            pc.claim_sequence,
            pc.claim_text,
            pc.dependent,
            pc.claim_number,
            pc.exemplary
        FROM public.patent_claims pc
        INNER JOIN public.patents p
            ON pc.patent_id = p.basic_patent_id
        WHERE p.basic_patent_id = %s
        ORDER BY claim_sequence
    """
    with conn.cursor(row_factory=rows.dict_row) as cur:
        cur.execute(sql, (basic_patent_id,))
        return list(cur.fetchall())


def fetch_cpc_rows_for_basic_patent_id(
    conn: psycopg.Connection,
    basic_patent_id: str,
) -> list[dict[str, Any]]:
    """
    Join through public.patents using basic_patent_id.
    DISTINCT helps avoid duplicates if multiple rows share a basic_patent_id.
    """
    sql = """
        SELECT DISTINCT
            pcc.cpc_sequence,
            pcc.cpc_section,
            pcc.cpc_class,
            pcc.cpc_subclass,
            pcc.cpc_group,
            pcc.cpc_type
        FROM public.patent_cpc_codes pcc
        INNER JOIN public.patents p
            ON pcc.patent_id = p.basic_patent_id
        WHERE p.basic_patent_id = %s
        ORDER BY cpc_sequence
    """
    with conn.cursor(row_factory=rows.dict_row) as cur:
        cur.execute(sql, (basic_patent_id,))
        return list(cur.fetchall())


# =========================================================
# JSON BUILD
# =========================================================

def build_output_json(
    patent_row: dict[str, Any],
    description_match: Optional[dict[str, Any]],
    claim_rows: list[dict[str, Any]],
    cpc_rows: list[dict[str, Any]],
    description_chunk_size: int = 3000,
    description_chunk_overlap: int = 250,
) -> dict[str, Any]:
    patent_id = patent_row["patent_id"]
    basic_patent_id = patent_row.get("basic_patent_id")

    cpc_codes_flat = parse_pg_text_array_2d(patent_row.get("cpc_codes"))
    assignees = split_semicolon_text(patent_row.get("assignee"))
    inventors = split_semicolon_text(patent_row.get("inventors"))

    description_text = None
    if description_match:
        description_text = description_match.get("description_text")

    description_chunks = chunk_text(
        text=description_text,
        chunk_size=description_chunk_size,
        overlap=description_chunk_overlap,
        prefix="detailed_description",
    )

    claims_json = []
    for row in claim_rows:
        claims_json.append(
            {
                "claim_sequence": row.get("claim_sequence"),
                "claim_number": row.get("claim_number"),
                "claim_text": row.get("claim_text"),
                "dependent": row.get("dependent"),
                "exemplary": row.get("exemplary"),
            }
        )

    cpc_json = []
    for row in cpc_rows:
        cpc_json.append(
            {
                "cpc_sequence": row.get("cpc_sequence"),
                "cpc_section": row.get("cpc_section"),
                "cpc_class": row.get("cpc_class"),
                "cpc_subclass": row.get("cpc_subclass"),
                "cpc_group": row.get("cpc_group"),
                "cpc_type": row.get("cpc_type"),
            }
        )

    description_section = []
    if description_text:
        description_section = [
            {
                "section_id": "detailed_description",
                "section_title": "Detailed Description",
                "section_order": 1,
                "text": description_text,
                "chunks": description_chunks,
            }
        ]

    output = {
        "document_metadata": {
            "document_id": patent_id,
            "document_type": "patent",
            "source": patent_row.get("source"),
            "source_url": patent_row.get("source_url"),
            "retrieved_on": safe_iso_date(patent_row.get("retrieved_on")),
            "input_hash": None,  # filled after document is assembled
            "original_patents_table_input_hash": patent_row.get("input_hash"),
            "source_json_path": patent_row.get("json_path"),
        },
        "patent_metadata": {
            "patent_id": patent_id,
            "basic_patent_id": basic_patent_id,
            "title": patent_row.get("title"),
            "abstract": patent_row.get("abstract"),
            "assignees": assignees,
            "inventors": inventors,
            "filing_date": safe_iso_date(patent_row.get("filing_date")),
            "publication_date": safe_iso_date(patent_row.get("publication_date")),
            "grant_date": safe_iso_date(patent_row.get("grant_date")),
            "application_number": patent_row.get("application_number"),
            "jurisdiction": patent_row.get("jurisdiction"),
            "us_only": patent_row.get("us_only"),
        },
        "classification": {
            "cpc_codes": cpc_codes_flat,
            "cpc_details": cpc_json,
        },
        "content": {
            "title": patent_row.get("title"),
            "abstract": patent_row.get("abstract"),
            "claims": claims_json,
            "description": {
                "full_text": description_text,
                "sections": description_section,
                "chunking": {
                    "strategy": "character_window_with_overlap",
                    "chunk_size": description_chunk_size,
                    "overlap": description_chunk_overlap,
                    "chunk_count": len(description_chunks),
                } if description_text else None,
            }
        },
        "derived_fields": {
            "process_steps": patent_row.get("process_steps"),
            "defects": patent_row.get("defects"),
            "equipment": patent_row.get("equipment"),
            "metrics": patent_row.get("metrics"),
            "abstract_length": patent_row.get("abstract_length"),
            "short_abstract_length": patent_row.get("short_abstract_length"),
            "claims_count": patent_row.get("claims"),
        },
        "join_metadata": {
            "joined_on": {
                "patents_table_column": "basic_patent_id",
                "description_json_key": "patent_id",
                "match_value": basic_patent_id,
            },
            "description_found": bool(description_text),
        }
    }

    output["document_metadata"]["input_hash"] = canonical_json_hash(output)
    return output


# =========================================================
# WRITE OUTPUT
# =========================================================

def write_output_json(output_root: Path, patent_id: str, doc: dict[str, Any]) -> Path:
    out_dir = output_root / patent_id
    ensure_dir(out_dir)
    out_path = out_dir / "source.json"
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


# =========================================================
# MAIN EXPORT
# =========================================================

def export_enriched_patent_jsons(
    conn_str: str,
    description_json_path: Path,
    output_root: Path,
    exclusion_list_path: Path,
    only_us: bool = False,
    grant_year_start: Optional[int] = None,
    grant_year_end: Optional[int] = None,
    min_relevance_score: Optional[int] = None,
    limit: Optional[int] = None,
    description_chunk_size: int = 3000,
    description_chunk_overlap: int = 250,
) -> None:
    ensure_dir(output_root)

    description_lookup = load_description_lookup(description_json_path)
    exclusion_ids = load_exclusion_ids(exclusion_list_path)

    with psycopg.connect(conn_str) as conn:
        patent_rows = fetch_patent_rows(
            conn,
            only_us=only_us,
            grant_year_start=grant_year_start,
            grant_year_end=grant_year_end,
            limit=limit,
            min_relevance_score=min_relevance_score,
        )
        print(f"Fetched qualifying patents from DB: {len(patent_rows):,}")

        before_exclusions = len(patent_rows)
        patent_rows = [
            row for row in patent_rows
            if normalize_text(row.get("patent_id")) not in exclusion_ids
        ]
        excluded = before_exclusions - len(patent_rows)
        print(f"Excluded gold-standard evidence patents: {excluded:,}")
        print(f"Patents remaining for export: {len(patent_rows):,}")

        written = 0
        matched = 0

        for patent_row in patent_rows:
            patent_id = patent_row["patent_id"]
            basic_patent_id = normalize_text(patent_row.get("basic_patent_id"))

            description_match = description_lookup.get(basic_patent_id) if basic_patent_id else None
            if description_match:
                matched += 1

            # SQL child-table joins also use patents.basic_patent_id
            claim_rows = (
                fetch_claims_for_basic_patent_id(conn, basic_patent_id)
                if basic_patent_id else []
            )
            cpc_rows = (
                fetch_cpc_rows_for_basic_patent_id(conn, basic_patent_id)
                if basic_patent_id else []
            )

            doc = build_output_json(
                patent_row=patent_row,
                description_match=description_match,
                claim_rows=claim_rows,
                cpc_rows=cpc_rows,
                description_chunk_size=description_chunk_size,
                description_chunk_overlap=description_chunk_overlap,
            )

            out_path = write_output_json(output_root, patent_id, doc)
            written += 1
            print(f"Wrote: {out_path}")

    print()
    print(f"Done. Wrote {written:,} JSON files.")
    print(f"Description matches found: {matched:,}")


if __name__ == "__main__":
    export_enriched_patent_jsons(
        conn_str=DB_CONN_STR,
        description_json_path=DESCRIPTION_JSON_PATH,
        output_root=OUTPUT_ROOT,
        exclusion_list_path=EXCLUSION_LIST_PATH,
        only_us=ONLY_US,
        grant_year_start=GRANT_YEAR_START,
        grant_year_end=GRANT_YEAR_END,
        limit=LIMIT,
        min_relevance_score=MIN_RELEVANCE_SCORE,
        description_chunk_size=DESCRIPTION_CHUNK_SIZE,
        description_chunk_overlap=DESCRIPTION_CHUNK_OVERLAP,
    )
