# Evidence-Corpus Exclusion Protocol

The gold standard was initially developed from non-patent semiconductor manufacturing sources, including public technical materials related to SEMI standards and semiconductor manufacturing practices. Patent-corpus model outputs could identify candidate concepts and relationships, but experimental outputs were not accepted as gold-standard evidence. Candidate assertions required human adjudication and independent source validation.

When a patent from the candidate experimental corpus is used as direct evidence to establish or validate a gold-standard entity or relationship, that patent is excluded from eligibility for the final comparative experimental corpus. This maintains document-level separation between gold-standard evidence and final model inputs and prevents evidence/reference leakage.

The exclusion ledger in `experimental_corpus_exclusions.csv` is authoritative for patent-level exclusions. Before the final experimental corpus is frozen, its document IDs must be checked against this ledger. Any collision must be replaced once using a deterministic replacement procedure applied identically across all models and prompt conditions.
