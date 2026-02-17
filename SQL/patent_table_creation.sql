-- ============================================================
-- Praxis Patent Corpus + Experiments (PostgreSQL)
-- Creates: patents, patent_sections, annotations, prompts,
--          experiments, experiment_results, ontology_outputs
-- ============================================================

BEGIN;

-- For UUID generation
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------- ENUMS ----------
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'section_type') THEN
    CREATE TYPE section_type AS ENUM ('abstract', 'claims', 'description', 'background', 'summary', 'figures');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'annotation_type') THEN
    CREATE TYPE annotation_type AS ENUM ('gold', 'silver', 'auto');
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'model_type') THEN
    CREATE TYPE model_type AS ENUM ('general', 'domain_adapted');
  END IF;
END$$;

CREATE TABLE IF NOT EXISTS patent_searches (
  search_id           INT PRIMARY KEY,
  topic               TEXT,
  expected_results    TEXT,
  search_term         TEXT
 );
  

CREATE TABLE IF NOT EXISTS stage_patents (
  search_id			  INTEGER NOT NULL REFERENCES patent_searches(search_id) ON DELETE CASCADE,
  patent_id           TEXT,             -- e.g., US12345678B2
  title               TEXT NOT NULL,
  abstract            TEXT,                          -- optional: store here for convenience
  assignee            TEXT,
  inventors           TEXT,                        -- optional list
  filing_date         DATE,
  publication_date    DATE,
  grant_date          DATE,
  application_number  TEXT,
  cpc_codes           TEXT[],                        -- e.g., H01L...
  uspc_codes          TEXT[],                        -- legacy, optional
  citations_count     INTEGER CHECK (citations_count >= 0),
  source              TEXT NOT NULL DEFAULT 'google_patents',
  source_url          TEXT,
  retrieved_on        DATE NOT NULL DEFAULT CURRENT_DATE,
  us_only             BOOLEAN NOT NULL DEFAULT TRUE,
  extra_metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY (search_id, patent_id)
);

CREATE INDEX IF NOT EXISTS idx_stage_patents_publication_date ON stage_patents (publication_date);
CREATE INDEX IF NOT EXISTS idx_stage_patents_assignee         ON stage_patents (assignee);
CREATE INDEX IF NOT EXISTS idx_stage_patents_cpc_codes_gin    ON stage_patents USING GIN (cpc_codes);
CREATE INDEX IF NOT EXISTS idx_stage_patents_extra_metadata   ON stage_patents USING GIN (extra_metadata);

CREATE TABLE IF NOT EXISTS stage_patent_claims (
  patent_id           TEXT NOT NULL,             -- e.g., US12345678B2
  claim_sequence      INT NOT NULL,
  claim_text          TEXT,
  dependent           TEXT,
  claim_number        INT NOT NULL,
  exemplary           int,
  PRIMARY KEY (patent_id,claim_number)
);

CREATE TABLE IF NOT EXISTS stage_patent_cpc (
  patent_id			  TEXT NOT NULL,
  cpc_sequence		  INT NOT NULL,
  cpc_section		  TEXT,
  cpc_class			  TEXT,
  cpc_subclass		  TEXT,
  cpc_group			  TEXT,
  cpc_type			  TEXT,
  PRIMARY KEY (patent_id, cpc_sequence)
 );

-- ---------- CORE PATENT METADATA ----------
CREATE TABLE IF NOT EXISTS patents (
  patent_id           TEXT PRIMARY KEY,             -- e.g., US12345678B2
  title               TEXT NOT NULL,
  abstract            TEXT,                          -- optional: store here for convenience
  assignee            TEXT,
  inventors           TEXT[],                        -- optional list
  filing_date         DATE,
  publication_date    DATE,
  grant_date          DATE,
  application_number  TEXT,
  cpc_codes           TEXT[],                        -- e.g., H01L...
  uspc_codes          TEXT[],                        -- legacy, optional
  citations_count     INTEGER CHECK (citations_count >= 0),
  source              TEXT NOT NULL DEFAULT 'google_patents',
  source_url          TEXT,
  retrieved_on        DATE NOT NULL DEFAULT CURRENT_DATE,
  us_only             BOOLEAN NOT NULL DEFAULT TRUE,
  extra_metadata      JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_patents_publication_date ON patents (publication_date);
CREATE INDEX IF NOT EXISTS idx_patents_assignee         ON patents (assignee);
CREATE INDEX IF NOT EXISTS idx_patents_cpc_codes_gin    ON patents USING GIN (cpc_codes);
CREATE INDEX IF NOT EXISTS idx_patents_extra_metadata   ON patents USING GIN (extra_metadata);

-- ---------- PATENT SECTIONS (POINTERS TO FILES OR STORED TEXT) ----------
CREATE TABLE IF NOT EXISTS patent_sections (
  section_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  patent_id      TEXT NOT NULL REFERENCES patents(patent_id) ON DELETE CASCADE,
  section        section_type NOT NULL,
  -- If you store text in files, use text_path; if you store in DB, use section_text.
  text_path      TEXT,
  section_text   TEXT,
  char_count     INTEGER GENERATED ALWAYS AS (
    COALESCE(length(section_text), 0)
  ) STORED,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT chk_one_of_text_or_path CHECK (
    (text_path IS NOT NULL AND section_text IS NULL)
    OR
    (text_path IS NULL AND section_text IS NOT NULL)
  ),
  CONSTRAINT uq_patent_section UNIQUE (patent_id, section)
);

CREATE INDEX IF NOT EXISTS idx_sections_patent_id ON patent_sections (patent_id);

-- ---------- ANNOTATIONS (GOLD/SILVER/AUTO) ----------
CREATE TABLE IF NOT EXISTS annotations (
  annotation_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  patent_id       TEXT NOT NULL REFERENCES patents(patent_id) ON DELETE CASCADE,
  ann_type        annotation_type NOT NULL DEFAULT 'gold',
  annotator       TEXT,                       -- person or system name
  version         TEXT NOT NULL DEFAULT 'v1',  -- you can bump this
  annotation_path TEXT,                       -- pointer to JSON annotation file
  annotation_json JSONB,                      -- optional: store in DB instead of file
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT chk_one_of_ann_or_path CHECK (
    (annotation_path IS NOT NULL AND annotation_json IS NULL)
    OR
    (annotation_path IS NULL AND annotation_json IS NOT NULL)
  )
);

CREATE INDEX IF NOT EXISTS idx_annotations_patent_id ON annotations (patent_id);
CREATE INDEX IF NOT EXISTS idx_annotations_json      ON annotations USING GIN (annotation_json);

-- ---------- PROMPTS (TO REPRODUCE RUNS) ----------
CREATE TABLE IF NOT EXISTS prompts (
  prompt_id     TEXT PRIMARY KEY,            -- e.g., "schema_gen_v3"
  description   TEXT,
  template      TEXT NOT NULL,               -- prompt text (can include placeholders)
  parameters    JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g., temperature, max_tokens
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_prompts_params ON prompts USING GIN (parameters);

-- ---------- EXPERIMENTS (A SINGLE RUN CONFIG) ----------
CREATE TABLE IF NOT EXISTS experiments (
  experiment_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name            TEXT NOT NULL,                     -- "baseline_gpt_general_v1"
  model_name      TEXT NOT NULL,                     -- "gpt-4.1", "llama-3.1-70b", etc.
  model_class     model_type NOT NULL,               -- general vs domain_adapted
  prompt_id       TEXT REFERENCES prompts(prompt_id),
  run_notes       TEXT,
  run_config      JSONB NOT NULL DEFAULT '{}'::jsonb, -- seed, temp, tools, parsing rules
  code_version    TEXT,                               -- git commit hash
  dataset_version TEXT,                               -- your corpus snapshot label
  started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at    TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_experiments_started_at ON experiments (started_at);
CREATE INDEX IF NOT EXISTS idx_experiments_model      ON experiments (model_name);
CREATE INDEX IF NOT EXISTS idx_experiments_run_config ON experiments USING GIN (run_config);

-- ---------- PER-PATENT RESULTS FOR AN EXPERIMENT ----------
CREATE TABLE IF NOT EXISTS experiment_results (
  experiment_id        UUID NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
  patent_id            TEXT NOT NULL REFERENCES patents(patent_id) ON DELETE CASCADE,

  -- Core metrics (adapt as your scoring matures)
  semantic_score       DOUBLE PRECISION,  -- your semantic preservation score
  hallucination_rate   DOUBLE PRECISION,  -- % unsupported entities/relations
  entity_f1_micro      DOUBLE PRECISION,
  entity_f1_macro      DOUBLE PRECISION,
  relation_f1_micro    DOUBLE PRECISION,
  relation_f1_macro    DOUBLE PRECISION,

  -- Counts for transparency
  extracted_entity_cnt INTEGER CHECK (extracted_entity_cnt IS NULL OR extracted_entity_cnt >= 0),
  extracted_rel_cnt    INTEGER CHECK (extracted_rel_cnt IS NULL OR extracted_rel_cnt >= 0),
  hallucinated_cnt     INTEGER CHECK (hallucinated_cnt IS NULL OR hallucinated_cnt >= 0),

  -- Output pointers / blobs
  output_path          TEXT,     -- pointer to extracted schema/ontology JSON
  output_json          JSONB,     -- optional: store output in DB
  errors               TEXT,
  created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),

  PRIMARY KEY (experiment_id, patent_id),
  CONSTRAINT chk_one_of_output_or_path CHECK (
    (output_path IS NOT NULL AND output_json IS NULL)
    OR
    (output_path IS NULL AND output_json IS NOT NULL)
    OR
    (output_path IS NULL AND output_json IS NULL)  -- allow empty if run failed
  )
);

CREATE INDEX IF NOT EXISTS idx_results_patent_id   ON experiment_results (patent_id);
CREATE INDEX IF NOT EXISTS idx_results_scores      ON experiment_results (semantic_score, hallucination_rate);
CREATE INDEX IF NOT EXISTS idx_results_output_json ON experiment_results USING GIN (output_json);

-- ---------- OPTIONAL: ONTOLOGY OUTPUTS AS A SEPARATE TABLE ----------
-- Useful if you output multiple artifacts per patent per experiment
CREATE TABLE IF NOT EXISTS ontology_outputs (
  output_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  experiment_id   UUID NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
  patent_id       TEXT NOT NULL REFERENCES patents(patent_id) ON DELETE CASCADE,
  artifact_type   TEXT NOT NULL,          -- "entities", "relations", "schema", "full_bundle"
  artifact_path   TEXT,
  artifact_json   JSONB,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT chk_one_of_artifact_or_path CHECK (
    (artifact_path IS NOT NULL AND artifact_json IS NULL)
    OR
    (artifact_path IS NULL AND artifact_json IS NOT NULL)
  )
);

CREATE INDEX IF NOT EXISTS idx_outputs_experiment ON ontology_outputs (experiment_id);
CREATE INDEX IF NOT EXISTS idx_outputs_patent     ON ontology_outputs (patent_id);
CREATE INDEX IF NOT EXISTS idx_outputs_json       ON ontology_outputs USING GIN (artifact_json);

COMMIT;

-- Quick sanity check:
-- \dt
-- SELECT COUNT(*) FROM patents;