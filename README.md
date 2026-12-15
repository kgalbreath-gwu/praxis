# A Domain-Adapted Prompting Framework for Ontology Induction in Semiconductor Manufacturing

## Overview

This repository contains the implementation and experimental framework for my Doctor of Engineering (DEng) praxis in Artificial Intelligence / Machine Learning.

The research investigates how effectively domain-adapted prompting with large language models (LLMs) can perform ontology induction from unstructured semiconductor manufacturing data.

The core focus is on generating structured, machine-interpretable representations of domain knowledge while ensuring:
* Semantic fidelity
* Reduction of hallucinated concepts and relationships
* Improved performance over general-purpose LLMs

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

## Author

Kevin Galbreath  
Doctor of Engineering (AI/ML) Candidate  
George Washington University  

## License

For academic and research use. Licensing TBD.

## Notes

This repository is under active development as part of ongoing doctoral research. Experimental results and structure may evolve.
