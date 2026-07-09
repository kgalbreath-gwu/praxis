import pandas as pd
import inflect
import re
from config import ENTITIES_FILE
from config import GOLD_ROOT

p = inflect.engine()

OUTPUT_FILE = GOLD_ROOT / "normalization_dictionary_generated.csv"

def split_camel_case(text: str) -> str:

    """

    ParticleDefect -> Particle Defect

    LowKDielectric -> Low K Dielectric

    ProcessChamber -> Process Chamber

    """

    return re.sub(

        r'(?<!^)(?=[A-Z])',

        ' ',

        text

    ).strip()

entities = pd.read_csv(
    ENTITIES_FILE
)

rows = []

for _, row in entities.iterrows():

    canonical = row["preferred_name"]
    entity_id = row["entity_id"]
    spaced = split_camel_case(canonical)

    rows.append({
        "alias": canonical.lower(),
        "canonical_name": canonical,
        "canonical_entity_id": entity_id,
        "notes": "case normalization"
    })

    if spaced.lower() != canonical.lower():
        rows.append({
            "alias": spaced.lower(),
            "canonical_name": canonical,
            "canonical_entity_id": entity_id,
            "notes": "camel case split"
        })

    plural = p.plural(canonical)

    if plural.lower() != canonical.lower():
        rows.append({
            "alias": plural.lower(),
            "canonical_name": canonical,
            "canonical_entity_id": entity_id,
            "notes": "plural normalization"
        })

    spaced_plural = p.plural(spaced)

    if spaced_plural.lower() != spaced.lower():
        rows.append({
            "alias": spaced_plural.lower(),
            "canonical_name": canonical,
            "canonical_entity_id": entity_id,
            "notes": "camel case split plural"
        })

    rows.append({
        "alias": spaced.lower().replace(" ", "_"),
        "canonical_name": canonical,
        "canonical_entity_id": entity_id,
        "notes": "underscore variant"
    })

df = pd.DataFrame(rows)

df = df.drop_duplicates(
    subset=["alias"]
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"Generated {len(df)} normalization entries")