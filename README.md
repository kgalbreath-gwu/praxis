# Domain-Adapted Large Language Models for Ontology Induction in Semiconductor Defect Engineering

## Overview

This repository contains the implementation and experimental framework for my Doctor of Engineering (DEng) praxis in Artificial Intelligence / Machine Learning.

The research investigates how effectively domain-adapted large language models (LLMs) can perform ontology induction from unstructured semiconductor defect engineering data, including patents, industry standards, and technical publications.

The core focus is on generating structured, machine-interpretable representations of domain knowledge while ensuring:
	•	Semantic fidelity
	•	Reduction of hallucinated concepts and relationships
	•	Improved performance over general-purpose LLMs

## Research Objectives

This work is guided by the following research questions:
	1.	Ontology Induction Feasibility
Can LLMs automatically induce ontologies from unstructured semiconductor engineering text?
	2.	Domain Adaptation Advantage
Do domain-adapted LLMs outperform general-purpose LLMs in ontology quality?
	3.	Hallucination Reduction
Do domain-adapted LLMs reduce hallucinated entities and relationships?

## Experimental Framework

The repository includes a modular experiment harness for evaluating ontology generation across multiple document sets.

Key Concepts
	•	Experiment: A collection of runs with shared configuration
	•	Experiment Run: A single execution over a document batch
	•	Batch Processing: Multiple documents (e.g., patents) processed together
	•	Ontology Output:
	•	Entities (concepts)
	•	Attributes (properties)
	•	Relationships (edges)

Evaluation Metrics
	•	Entity Precision / Recall / F1
	•	Relationship Precision / Recall / F1
	•	Semantic Preservation Score
	•	Hallucination Rate

## Project Structure
.
├── app/
│   ├── llm/                 # LLM interfaces and prompt engineering
│   ├── ontology/           # Ontology construction and normalization
│   ├── evaluation/         # Metrics and scoring logic
│   └── utils/              # Helper utilities
│
├── data/
│   ├── patents/            # Patent corpus (primary dataset)
│   ├── standards/          # SEMI and related standards
│   └── papers/             # Conference publications
│
├── db/
│   ├── schema.sql          # Experiment tracking schema
│   └── migrations/
│
├── experiments/
│   ├── harness.py          # Experiment runner
│   └── configs/            # Configurations (models, prompts, batches)
│
├── notebooks/              # Analysis and exploration
├── tests/
├── requirements.txt
└── README.md

## Data Sources

The system operates on heterogeneous technical corpora:
	•	Patents (primary dataset)
	•	SEMI Standards and Industry Documentation
	•	Conference and Technical Papers

Each document is processed into:
	1.	Raw unstructured text
	2.	Intermediate representations (optional)
	3.	Induced ontology (final output)

## Methodology
1.	Document Ingestion
	•	Normalize and preprocess technical text
2.	LLM-Based Ontology Induction
	•	Extract entities, attributes, and relationships
	•	Apply domain-adapted prompting or fine-tuning
3.	Ontology Structuring
	•	Normalize outputs into a consistent schema/graph format
4.	Evaluation
	•	Compare generated ontology against reference or heuristic baselines
	•	Quantify hallucinations and semantic alignment

⸻

## Hallucination Definition

A hallucination is defined as:

Any generated entity, attribute, or relationship not grounded in the source document.

### Calculation
hallucination_rate = hallucinated_elements / total_generated_elements

Batch-level hallucination rates are computed across all documents in a run.

## Getting Started

1. Clone the Repository
git clone https://github.com/yourusername/ontology-induction-llm.git
cd ontology-induction-llm

2. Set Up Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

3. Configure Environment
OPENAI_API_KEY=your_api_key_here
DATABASE_URL=your_database_connection

4. Initialize Database
psql -U your_user -d your_db -f db/schema.sql

5. Run Experiment
python experiments/harness.py 
