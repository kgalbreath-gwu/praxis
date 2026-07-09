SELECT
    prompt_version,

    COUNT(*) AS runs,

    AVG(table_count) AS avg_tables,
    AVG(relationship_count) AS avg_relationships,

    AVG(
        CASE 
            WHEN table_count > 0 
            THEN jsonb_array_length(unsupported_tables)::float / table_count
            ELSE 0
        END
    ) AS avg_hallucination_rate,

    COUNT(*) FILTER (
        WHERE jsonb_array_length(unsupported_tables) > 0
    )::float / COUNT(*) AS pct_runs_with_hallucination,

    COUNT(*) FILTER (
        WHERE valid_json = TRUE
    )::float / COUNT(*) AS valid_json_rate

FROM    experiments e
        INNER JOIN experiment_runs er
            ON e.experiment_id = er.experiment_id
WHERE   e.experiment_name = 'exp3_single_doc_schema_mutiple_patents'
        AND er.pipeline_version = 'v2_instrumented'
GROUP BY er.prompt_version;

