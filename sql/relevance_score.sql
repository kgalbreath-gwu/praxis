/*
1.) Add columns to patents table for relevance scoring:
    - cpc_score (integer)
    - keyword_score (integer)
    - total_relevance_score (integer)
2.) Create a new table to store relevance scores for each patent:
    CREATE TABLE patent_relevance_scores (
        patent_id INTEGER PRIMARY KEY,
        cpc_score INTEGER,
        keyword_score INTEGER,
        total_relevance_score INTEGER,
        FOREIGN KEY (patent_id) REFERENCES patents(patent_id)
    );
3.) Populate the patent_relevance_scores table with calculated scores based on CPC codes and keyword presence in title and abstract.
4.) Write a query to retrieve patents with relevance scores above a certain threshold, ordered by total_relevance_score in descending order.
*/

/*
    CREATE TABLE patent_relevance_scores (
        patent_id TEXT PRIMARY KEY,
        cpc_score INTEGER,
        keyword_score INTEGER,
        total_relevance_score INTEGER,
        FOREIGN KEY (patent_id) REFERENCES patents(patent_id)
    );
*/

WITH base AS (
    SELECT
        p.patent_id,
        p.title,
        p.abstract,
        p.grant_date,
        STRING_AGG(DISTINCT c.cpc_subclass, ', ' ORDER BY c.cpc_subclass) AS cpc_codes,

        MAX(CASE WHEN c.cpc_subclass LIKE 'H01L%' THEN 10 ELSE 0 END) AS h01l_score,
        MAX(CASE WHEN c.cpc_subclass LIKE 'G03F%' THEN 8 ELSE 0 END) AS g03f_score,
        MAX(CASE WHEN c.cpc_subclass LIKE 'G01N%' THEN 6 ELSE 0 END) AS g01n_score,
        MAX(CASE WHEN c.cpc_subclass LIKE 'G05B%' THEN 5 ELSE 0 END) AS g05b_score,
        MAX(CASE WHEN c.cpc_subclass LIKE 'C23C%' THEN 6 ELSE 0 END) AS c23c_score

    FROM patents p
    JOIN patent_cpc_codes c
        ON p.basic_patent_id = c.patent_id
    WHERE p.grant_date >= DATE '2000-01-01'
      AND p.grant_date < DATE '2020-01-01'
    GROUP BY
        p.patent_id,
        p.title,
        p.abstract,
        p.grant_date
),
scored AS (
    SELECT
        *,
        (
            h01l_score +
            g03f_score +
            g01n_score +
            g05b_score +
            c23c_score
        ) AS cpc_score,

        (
            CASE WHEN lower(title || ' ' || abstract) LIKE '%wafer%' THEN 5 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%defect%' THEN 7 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%etch%' THEN 5 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%deposition%' THEN 5 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%lithograph%' THEN 6 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%inspection%' THEN 5 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%metrology%' THEN 6 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%overlay%' THEN 6 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%critical dimension%' THEN 7 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%cmp%' THEN 7 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%chemical mechanical%' THEN 7 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%particle%' THEN 5 ELSE 0 END +
            CASE WHEN lower(title || ' ' || abstract) LIKE '%contamination%' THEN 5 ELSE 0 END
        ) AS keyword_score
    FROM base
)

INSERT INTO patent_relevance_scores (patent_id, cpc_score, keyword_score, total_relevance_score)
SELECT
    patent_id,
    cpc_score,
    keyword_score,
    CASE 
        WHEN cpc_score > 0 THEN cpc_score + keyword_score
        ELSE 0
    END AS total_relevance_score
FROM scored;


SELECT  total_relevance_score
        ,count(*)   
FROM    patent_relevance_scores
WHERE   total_relevance_score > 0
group by total_relevance_score
order by total_relevance_score desc;

/*
Total - 138,360
0 - 74,503
*/

/*
SELECT
    patent_id,
    title,
    abstract,
    grant_date,
    cpc_codes,
    cpc_score,
    keyword_score,
    cpc_score + keyword_score AS total_relevance_score
FROM scored
WHERE cpc_score > 0
ORDER BY total_relevance_score DESC;
*/