from pathlib import Path

from ontology_corpus_induction_v1 import (
    load_json,
    write_json,
    merge_evidence_items,
    rehydrate_semantic_refinement,
)

base_dir = Path(
    "/home/kevin/gx10_share/praxis/data/experiments/exp9_model_comparison/seed42/corpus_run_20260721_201638_gpt-5.5/final_ontology"
)

consolidated = load_json(
    base_dir / "deterministic_consolidated_ontology.json"
)

refinement_input = load_json(
    base_dir / "deterministic_refinement_input.json"
)

semantic = load_json(
    base_dir / "semantic_refinement_output.json"
)

print(consolidated["entities"][0].keys())
print()
print(consolidated["entities"][0])

sample_evidence = consolidated["entities"][0]["evidence"]

print("Evidence before helper:", sample_evidence)
print(
    "Evidence after helper:",
    merge_evidence_items(sample_evidence),
)

final_ontology, metadata = rehydrate_semantic_refinement(
    consolidated_ontology=consolidated,
    refinement_input=refinement_input,
    semantic_refinement=semantic,
)

print(f"Entities: {len(final_ontology['entities'])}")
print(f"Triples: {len(final_ontology['triples'])}")

print()

print(
    "Entity evidence:",
    sum(
        len(e.get("evidence", []))
        for e in final_ontology["entities"]
    )
)

print(
    "Triple evidence:",
    sum(
        len(t.get("evidence", []))
        for t in final_ontology["triples"]
    )
)

print(
    "Supporting patents:",
    len({
        p
        for e in final_ontology["entities"]
        for p in e.get("supporting_patents", [])
    })
)

print(
    "First final entity evidence:",
    final_ontology["entities"][0]["evidence"],
)