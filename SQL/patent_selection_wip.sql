SELECT  COUNT(*)
FROM    patents;

SELECT  *
FROM    patents
    WHERE grant_date >= DATE '2025-01-01'
      AND grant_date < DATE '2026-01-01'
LIMIT 50;

SELECT  *
FROM    patent_cpc_codes
WHERE   cpc_subclass IN ('H01L', 'G03F', 'G01N', 'G05B', 'C23C')
LIMIT 10;

SELECT
    cpc_subclass,
    COUNT(DISTINCT patent_id) AS patent_count
FROM patent_cpc_codes
GROUP BY cpc_subclass
ORDER BY patent_count DESC;

SELECT 
    p.patent_id,
    p.title,
    p.abstract
    
FROM patents p
JOIN patent_cpc_codes c
    ON p.basic_patent_id = c.patent_id
WHERE c.cpc_subclass IN ('H01L', 'G03F', 'G01N', 'G05B', 'C23C')
LIMIT 10;

SELECT DISTINCT
    p.patent_id,
    p.title,
    p.abstract,
    STRING_AGG(DISTINCT c.cpc_subclass, ', ') AS cpc_codes
FROM patents p
JOIN patent_cpc_codes c
    ON p.basic_patent_id = c.patent_id
WHERE EXISTS (
    SELECT 1
    FROM patent_cpc_codes c2
    WHERE c2.patent_id = p.basic_patent_id
        AND c2.cpc_subclass IN ('H01L', 'G03F', 'G01N', 'G05B', 'C23C')   
)
GROUP BY
    p.patent_id,
    p.title,
    p.abstract;

    