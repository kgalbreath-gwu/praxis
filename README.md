# Domain-Adapted Large Language Models for Ontology Induction in Semiconductor Defect Engineering

## Overview

This repository contains the implementation and experimental framework for my Doctor of Engineering (DEng) praxis in Artificial Intelligence / Machine Learning.

The research investigates how effectively domain-adapted large language models (LLMs) can perform ontology induction from unstructured semiconductor defect engineering data, including patents, industry standards, and technical publications.

The core focus is on generating structured, machine-interpretable representations of domain knowledge while ensuring:
* Semantic fidelity
* Reduction of hallucinated concepts and relationships
* Improved performance over general-purpose LLMs

## Research Objectives

This work is guided by the following research questions:
1. Ontology Induction Feasibility
	- Can LLMs automatically induce ontologies from unstructured semiconductor engineering text?
1. Domain Adaptation Advantage
	- Do domain-adapted LLMs outperform general-purpose LLMs in ontology quality?
1. Hallucination Reduction
	- Do domain-adapted LLMs reduce hallucinated entities and relationships?

## Experimental Framework

The repository includes a modular experiment harness for evaluating ontology generation across multiple document sets.

Key Concepts
* Experiment: A collection of runs with shared configuration
* Experiment Run: A single execution over a document batch
* Batch Processing: Multiple documents (e.g., patents) processed together
* Ontology Output:
	* Entities (concepts)
	* Attributes (properties)
	* Relationships (edges)

Evaluation Metrics
* Entity Precision / Recall / F1
* Relationship Precision / Recall / F1
* Semantic Preservation Score
* Hallucination Rate

## Project Structure

![Project Structure Diagram](Images/project_structure.png)

## Data Sources

The system operates on heterogeneous technical corpora:
* Patents (primary dataset)
* SEMI Standards and Industry Documentation
* Conference and Technical Papers

Each document is processed into:
1. Raw unstructured text
1. Intermediate representations (optional)
1. Induced ontology (final output)

## Methodology
1. Document Ingestion
	* Normalize and preprocess technical text
1. LLM-Based Ontology Induction
	* Extract entities, attributes, and relationships
	* Apply domain-adapted prompting or fine-tuning
1. Ontology Structuring
	* Normalize outputs into a consistent schema/graph format
1. Evaluation
	* Compare generated ontology against reference or heuristic baselines
	* Quantify hallucinations and semantic alignment

## Hallucination Definition

A hallucination is defined as:

Any generated entity, attribute, or relationship not grounded in the source document.

### Calculation
hallucination_rate = hallucinated_elements / total_generated_elements

Batch-level hallucination rates are computed across all documents in a run.

## Getting Started

1. Clone the Repository
	* git clone https://github.com/yourusername/ontology-induction-llm.git
	* cd ontology-induction-llm

1. Set Up Environment
	* python -m venv venv
	* source venv/bin/activate
	* pip install -r requirements.txt

1. Configure Environment
	* OPENAI_API_KEY=your_api_key_here
 	* DATABASE_URL=your_database_connection

1. Initialize Database
	* psql -U your_user -d your_db -f db/schema.sql

1. Run Experiment
	* python experiments/harness.py 

## Batch Experiments
	* Multi-document batches (e.g., 5, 20, 50 patents)
	* Random sampling with seed tracking
	* Stored batch metadata for reproducibility

## Outputs
	* Induced ontology (JSON / graph format)
	* Evaluation metrics (F1, hallucination rate, etc.)
	* Experiment metadata (model, parameters, dataset, seed)

## Key Design Decisions
	* PostgreSQL for experiment tracking and reproducibility
	* Hybrid storage (database + JSON artifacts)
	* Modular LLM abstraction layer for model comparison
	* Batch-aware evaluation pipeline

## Future Work
	* Paragraph-aware semantic chunking (vs fixed windows)
	* Ontology alignment scoring against expert-defined schemas
	* Knowledge graph integration (Neo4j / RDF)
	* Cross-domain generalization experiments
	* Fine-tuning strategies for domain adaptation

## Contributions

This is an academic research project; collaboration and feedback are welcome.

## Author

Kevin Galbreath  
Doctor of Engineering (AI/ML) Candidate  
George Washington University  

## License

For academic and research use. Licensing TBD.

## Notes

This repository is under active development as part of ongoing doctoral research. Experimental results and structure may evolve.
