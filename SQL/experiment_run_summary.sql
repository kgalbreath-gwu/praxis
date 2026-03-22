SELECT
    e.experiment_id,
    e.experiment_name,
    COUNT(*) AS total_runs,
    AVG(er.table_count) AS avg_tables,
    AVG(er.relationship_count) AS avg_relationships,

    AVG(
        CASE 
            WHEN er.table_count > 0 
            THEN jsonb_array_length(er.unsupported_tables)::float / er.table_count
            ELSE 0
        END
    ) AS avg_hallucination_rate,

    COUNT(*) FILTER (
        WHERE jsonb_array_length(er.unsupported_tables) > 0
    )::float / COUNT(*) AS pct_runs_with_hallucination

FROM    experiments e
        INNER JOIN experiment_runs er
            ON e.experiment_id = er.experiment_id
WHERE   e.experiment_name = 'exp3_single_doc_schema_mutiple_patents'
GROUP BY e.experiment_id, e.experiment_name;

SELECT
    er.table_count,
    COUNT(*) AS freq
FROM    experiments e
        INNER JOIN experiment_runs er
            ON e.experiment_id = er.experiment_id
WHERE   e.experiment_name = 'exp3_single_doc_schema_mutiple_patents'
GROUP BY er.table_count
ORDER BY er.table_count;

SELECT
    value AS hallucinated_table,
    COUNT(*) AS frequency
FROM experiment_runs,
     jsonb_array_elements_text(unsupported_tables)
GROUP BY value
ORDER BY frequency DESC;