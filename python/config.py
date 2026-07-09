from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# =====================================================
# PROJECT ROOTS
# =====================================================

PROJECT_ROOT = Path("/home/kevin/repos/praxis")

DATA_ROOT = Path("/home/kevin/gx10_share/praxis")

# =====================================================
# DATABASE
# =====================================================

DB_CONN_STR = os.getenv("DB_CONN_STR")

# =====================================================
# GOLD STANDARD
# =====================================================

GOLD_ROOT = PROJECT_ROOT / "gold_standard" / "gold_standard_v0_4"
ONTOLOGY_VERSION = "gold_standard_v0_4"

ENTITIES_FILE = GOLD_ROOT / "entities.csv"
RELATIONS_FILE = GOLD_ROOT / "relations.yaml"
TRIPLES_FILE = GOLD_ROOT / "triples.csv"
NORMALIZATION_FILE = GOLD_ROOT / "normalization_dictionary.csv"

# =====================================================
# PATENT DATA
# =====================================================

PATENT_ROOT = DATA_ROOT / "data/patents"

DESCRIPTION_JSON = Path(
    "/home/kevin/gx10_share/g_detail_desc_text_2025_matches.json"
)

# =====================================================
# EXPERIMENTS
# =====================================================

EXPERIMENT_ROOT = DATA_ROOT / "data/experiments"

EXP4_ROOT = (
    EXPERIMENT_ROOT /
    "exp4_single_doc_ontology_extraction_multiple_patents"
)

# =====================================================
# PROMPTS
# =====================================================

PROMPTS_ROOT = PROJECT_ROOT / "Prompts"

ONTOLOGY_PROMPTS_ROOT = PROMPTS_ROOT / "ontology_extraction"

# =====================================================
# OPENAI
# =====================================================

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini"
)