/*
UPDATE	stage_patents p
SET		cpc_codes = p.cpc_codes || ARRAY[cpc.cpc_subclass]::TEXT[]
FROM	stage_patent_cpc cpc
WHERE	p.basic_patent_id = cpc.patent_id
		AND cpc.cpc_subclass = 'G03F'
*/

SELECT	*
FROM	ALTER TABLE stage_patents
 ADD process_steps TEXT;
WHERE	cpc_codes IS NOT NULL
		AND jurisdiction = 'US'
LIMIT 100

--60,061

/*
ALTER TABLE stage_patents
 ADD process_steps TEXT;
 
ALTER TABLE stage_patents
 ADD defects TEXT;
 
 ALTER TABLE stage_patents
 ADD equipment TEXT;
 
 ALTER TABLE stage_patents
 ADD metrics TEXT;
 */
 
 UPDATE	stage_patents
 SET	process_steps = 'N';
 
 UPDATE	stage_patents
 SET	process_steps = 'Y'
 WHERE	title LIKE '%etch%'
        OR title LIKE '%deposition%'
        OR title LIKE '%CMP%'
        OR title LIKE 'lithography%';
        
 UPDATE	stage_patents
 SET	process_steps = 'Y'
 WHERE	abstract LIKE '%etch%'
        OR abstract LIKE '%deposition%'
        OR abstract LIKE '%CMP%'
        OR abstract LIKE 'lithography%';
        
    
 UPDATE	stage_patents AS p
 SET	process_steps = 'Y'
 WHERE	EXISTS
 		(
 			SELECT	*
 			FROM	stage_patent_claims AS c
 			WHERE	p.basic_patent_id = c.patent_id
 					AND 
 					(c.claim_text LIKE '%etch%'
        			OR c.claim_text LIKE '%deposition%'
        			OR c.claim_text LIKE '%CMP%'
        			OR c.claim_text LIKE 'lithography%')
        );
        
----

 UPDATE	stage_patents
 SET	defects = 'N';
 
 UPDATE	stage_patents
 SET	defects = 'Y'
 WHERE	title LIKE '%particle%'
        OR title LIKE '%line edge roughness%'
        OR title LIKE '%void%';
        
 UPDATE	stage_patents
 SET	defects = 'Y'
 WHERE	abstract LIKE '%particle%'
        OR abstract LIKE '%line edge roughness%'
        OR abstract LIKE '%void%';
        
    
 UPDATE	stage_patents AS p
 SET	defects = 'Y'
 WHERE	EXISTS
 		(
 			SELECT	*
 			FROM	stage_patent_claims AS c
 			WHERE	p.basic_patent_id = c.patent_id
 					AND (c.claim_text LIKE '%particle%'
        			OR c.claim_text LIKE '%line edge roughness%'
        			OR c.claim_text LIKE '%void%')
        );
        
----

 UPDATE	stage_patents
 SET	equipment = 'N';
 
 UPDATE	stage_patents
 SET	equipment = 'Y'
 WHERE	title LIKE '%plasma%'
        OR title LIKE '%chamber%'
        OR title LIKE '%tool%';
        
 UPDATE	stage_patents
 SET	equipment = 'Y'
 WHERE	abstract LIKE '%plasma%'
        OR abstract LIKE '%chamber%'
        OR abstract LIKE '%tool%';
        
    
 UPDATE	stage_patents AS p
 SET	equipment = 'Y'
 WHERE	EXISTS
 		(
 			SELECT	*
 			FROM	stage_patent_claims AS c
 			WHERE	p.basic_patent_id = c.patent_id
 					AND (c.claim_text LIKE '%plasma%'
        			OR c.claim_text LIKE '%chamber%'
        			OR c.claim_text LIKE '%tool%')
        );
        
----

 UPDATE	stage_patents
 SET	metrics = 'N';
 
 UPDATE	stage_patents
 SET	metrics = 'Y'
 WHERE	title LIKE '%yield%'
        OR title LIKE '%defect density%'
        OR title LIKE '%MTBF%';
        
 UPDATE	stage_patents
 SET	metrics = 'Y'
 WHERE	abstract LIKE '%yield%'
        OR abstract LIKE '%defect density%'
        OR abstract LIKE '%MTBF%';
        
    
 UPDATE	stage_patents AS p
 SET	metrics = 'Y'
 WHERE	EXISTS
 		(
 			SELECT	*
 			FROM	stage_patent_claims AS c
 			WHERE	p.basic_patent_id = c.patent_id
 					AND (c.claim_text LIKE '%yield%'
        			OR c.claim_text LIKE '%defect density%'
        			OR c.claim_text LIKE '%MTBF%')
        );
        
----

ALTER TABLE stage_patents
 ADD abstract_length INT;        
 
UPDATE	stage_patents
SET		abstract_length = 0;
 
UPDATE	stage_patents
SET		abstract_length = LENGTH(abstract);

ALTER TABLE stage_patents
 ADD short_abstract_length TEXT;        

UPDATE	stage_patents
SET		short_abstract_length = 'N';


SELECT	PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY abstract_length) AS percentile_5th
		,MIN(abstract_length)
		,MAX(abstract_length)
FROM	stage_patents

UPDATE	stage_patents
SET		short_abstract_length = 'Y'
WHERE	abstract_length < 1000;

---

SELECT	*
FROM	stage_patents
LIMIT 100

ALTER TABLE stage_patents
 ADD claims INT;
 
UPDATE	stage_patents
SET		claims = 0;

UPDATE	stage_patents p
SET		claims = c.claim_count
FROM	(
			SELECT	patent_id
					,COUNT(*) AS claim_count
			FROM	stage_patent_claims
			GROUP BY patent_id
		) AS c
WHERE	p.basic_patent_id = c.patent_id;


SELECT	COUNT(DISTINCT patent_id)
FROM	stage_patents
WHERE	jurisdiction = 'US'
		AND cpc_codes IS NOT NULL
		AND
		(
			process_steps = 'Y'
			OR
			defects = 'Y'
			OR
			equipment = 'Y'
			OR
			metrics = 'Y'
		)
		AND short_abstract_length = 'N'
		AND claims > 10




