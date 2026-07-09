--Process steps, early years
SELECT  COUNT(DISTINCT patent_id) AS total_patents
FROM    stage_patents
WHERE   jurisdiction = 'US'
        AND short_abstract_length = 'N'
        AND claims > 10
        AND grant_date >= '2010-01-01'
        AND grant_date < '2015-01-01'
        AND process_steps = 'Y';

--Process steps, middle years
SELECT  COUNT(DISTINCT patent_id) AS total_patents
FROM    stage_patents
WHERE   jurisdiction = 'US'
        AND short_abstract_length = 'N'
        AND claims > 10
        AND grant_date >= '2015-01-01'
        AND grant_date < '2020-01-01'
        AND process_steps = 'Y';

--Process steps, late years
SELECT  COUNT(DISTINCT patent_id) AS total_patents
FROM    stage_patents
WHERE   jurisdiction = 'US'
        AND short_abstract_length = 'N'
        AND claims > 10
        AND grant_date >= '2020-01-01'
        AND grant_date < '2025-01-01'
        AND process_steps = 'Y';

SELECT  COUNT(*)
FROM    patents p
        INNER JOIN patent_relevance_scores r
            ON p.patent_id = r.patent_id
WHERE   p.jurisdiction = 'US'
        AND p.short_abstract_length = 'N'
        AND p.claims > 10
        AND r.total_relevance_score > 50
        AND p.grant_date >= '2025-01-01'
        AND p.grant_date < '2026-01-01';

