from ontology_corpus_induction_v1_6 import build_entity_discovery_user_prompt
from ontology_corpus_induction_v1_6 import resolve_prompt_condition

test_batch = {
    "patent_count": 1,
    "patents": []
}

print("=== DOMAIN ADAPTIVE ===")
print(
    build_entity_discovery_user_prompt(
        test_batch,
        prompt_condition="domain_adaptive",
    )
)

print("\n=== GENERIC ===")
print(
    build_entity_discovery_user_prompt(
        test_batch,
        prompt_condition="generic",
    )
)

print("\n=== DOMAIN CONFIG ===")
print(resolve_prompt_condition("domain_adaptive"))

print("\n=== GENERIC CONFIG ===")
print(resolve_prompt_condition("generic"))